"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Also the
encode of a raw-text document under ``hf``, which takes gigatoken's encoder for the text both encoders read alike."""

from __future__ import annotations

import functools
import logging
import sys
import unicodedata
import weakref
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from transformers import PreTrainedTokenizerBase, TokenizersBackend
from transformers.tokenization_utils_base import TruncationStrategy
from transformers.utils import PaddingStrategy

from halo.env import env_flag

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
# A raw-text document whose length is a multiple of this is encoded by both encoders and compared.
_TEXT_ENCODE_CHECK_STRIDE = 251

# The gigatoken encoder of each tokenizer this process encodes raw text with; None where it keeps its own encode.
_text_encoders: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def _is_stock_fast_tokenizer(tokenizer: Any) -> bool:
    """Whether ``tokenizer(text)`` is transformers' own fast call: a ``TokenizersBackend`` whose class overrides neither
    ``__call__`` nor ``_encode_plus``. Read off ``type()``, not ``isinstance()``: the gigatoken proxy reports its
    wrapped tokenizer's class."""
    cls = type(tokenizer)
    return (
        issubclass(cls, TokenizersBackend)
        and cls.__call__ is PreTrainedTokenizerBase.__call__
        and cls._encode_plus is TokenizersBackend._encode_plus
    )


def _encode_with_backend(tokenizer: PreTrainedTokenizer, text: str) -> list[int]:
    """A stock fast tokenizer's ids through its backend's offsets-free call, which runs the same encoder without the
    character offsets the tokenizer's call computes and no row reads."""
    # The per-call backend state transformers sets before it encodes: an earlier call may have left any of it on.
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    backend = tokenizer.backend_tokenizer
    if backend.encode_special_tokens != tokenizer.split_special_tokens:
        backend.encode_special_tokens = tokenizer.split_special_tokens
    return backend.encode_batch_fast([text], add_special_tokens=False)[0].ids


@functools.cache
def _stable_code_points() -> np.ndarray:
    """True at each code point Unicode 3.2 assigns, a surrogate excepted. Every later Unicode table gives these the
    same properties, so two encoders built on tables of different versions split and normalize them alike; a code
    point assigned since is one they may read differently."""
    category = unicodedata.ucd_3_2_0.category
    codes = range(sys.maxunicode + 1)
    return np.fromiter((category(chr(code)) not in ("Cn", "Cs") for code in codes), dtype=bool, count=len(codes))


def _is_stable_text(text: str) -> bool:
    if text.isascii():
        return True
    return bool(_stable_code_points()[np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4")].all())


def _find_text_encoder(tokenizer: PreTrainedTokenizer) -> Any | None:
    """gigatoken's encoder for ``tokenizer``, or None with the reason logged: the package is absent or switched off
    (``HALO_GIGATOKEN_TEXT_ENCODE``), it cannot load the tokenizer, or its ids differ on a probe."""
    if tokenizer in _text_encoders:
        return _text_encoders[tokenizer]
    encoder, reason = None, None
    if gigatoken is None:
        reason = "the gigatoken package is not installed"
    elif not env_flag("HALO_GIGATOKEN_TEXT_ENCODE", True):
        reason = "HALO_GIGATOKEN_TEXT_ENCODE is off"
    else:
        try:
            encoder = gigatoken.Tokenizer(tokenizer)
            probes = _equivalence_probes(tokenizer)
            differing = [p for p in probes if encoder.encode(p).tolist() != _encode_with_backend(tokenizer, p)]
        except Exception as error:  # gigatoken names no error type for a tokenizer it cannot load or encode with
            encoder, reason = None, f"gigatoken cannot encode with it ({type(error).__name__}: {error})"
        else:
            if differing:
                encoder, reason = None, f"gigatoken's ids differ on the probe {differing[0][:60]!r}"
    if encoder is None:
        logger.info(f"Raw text of {tokenizer.name_or_path} is encoded by the tokenizer itself: {reason}.")
    else:
        logger.info(
            f"Raw text of {tokenizer.name_or_path} is encoded by gigatoken (ids verified on {len(probes)} probes)."
        )
    _text_encoders[tokenizer] = encoder
    return encoder


def _resolve_text_encoder(tokenizer: PreTrainedTokenizer) -> Any | None:
    """The encoder :func:`encode_text` takes for a stock fast tokenizer: gigatoken's, or None for the backend's."""
    # gigatoken always reads an added token inside the text as that token.
    return None if tokenizer.split_special_tokens else _find_text_encoder(tokenizer)


def warm_text_encoder(tokenizer: PreTrainedTokenizer) -> None:
    """Build what :func:`encode_text` reads for ``tokenizer`` (gigatoken's checked encoder and the code-point table)
    in this process, so that the workers a pool forks next inherit it and none builds and checks its own."""
    if _is_stock_fast_tokenizer(tokenizer) and _resolve_text_encoder(tokenizer) is not None:
        _stable_code_points()


def encode_text(tokenizer: PreTrainedTokenizer, text: str) -> np.ndarray:
    """The ``input_ids`` of ``tokenizer(text, add_special_tokens=False, truncation=False)``, as int32. A stock fast
    tokenizer encodes a document of code points both encoders read alike (:func:`_stable_code_points`) through
    gigatoken, and any other document through its backend's offsets-free call; any other tokenizer takes its own
    call. Raises when a document checked on both encoders gets different ids."""
    if not _is_stock_fast_tokenizer(tokenizer):
        return np.asarray(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"], dtype=np.int32)
    encoder = _resolve_text_encoder(tokenizer)
    if encoder is None or not _is_stable_text(text):
        return np.asarray(_encode_with_backend(tokenizer, text), dtype=np.int32)
    ids = encoder.encode(text).astype(np.int32)
    if len(text) % _TEXT_ENCODE_CHECK_STRIDE == 0 and ids.tolist() != _encode_with_backend(tokenizer, text):
        raise RuntimeError(
            f"gigatoken's ids differ from the ids of {tokenizer.name_or_path} on a document of {len(text)} characters "
            f"that starts {text[:60]!r}, so rows already encoded by it may differ too. Set "
            "HALO_GIGATOKEN_TEXT_ENCODE=0 to encode raw text with the tokenizer itself, and report the document."
        )
    return ids
