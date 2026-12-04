#!/usr/bin/env python
"""``encode_text`` gives the ids of the transformers call for every tokenizer: a stock fast tokenizer through
gigatoken for a document both encoders read alike and through its backend's offsets-free encode for any other, and
any other tokenizer through its own call."""

import functools
import logging
import os

import multiprocess
import numpy as np
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_and_pack_text, tokenize_dataset
from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, encode_text, warm_text_encoder

_CORPUS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Packing keeps a document boundary where the end of sequence token sits.",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
)
# What a forked worker of a test reads: set before the pool starts, so the worker holds the parent's objects.
_forked_work: dict = {}
_TEXTS = (
    *_CORPUS,
    "a",
    "   \n\t ",
    "text before </s> and <s> text after",
    "<unk></s></s>",
    " ".join(_CORPUS) * 20,
)


def _bpe_tokenizer() -> PreTrainedTokenizerFast:
    """A byte-level BPE with a normalizer and a post-processor that adds BOS and EOS, trained here on ``_CORPUS``."""
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<unk>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(_CORPUS, trainer)
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", pad_token="</s>", unk_token="<unk>"
    )


def _transformers_ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


def test_a_stock_fast_tokenizer_gives_the_ids_of_its_call_without_making_it(monkeypatch, subtests):
    tokenizer = _bpe_tokenizer()
    reference = {text: _transformers_ids(tokenizer, text) for text in _TEXTS}
    assert len(reference[_TEXTS[-1]]) > 1000

    def _no_call(self, *args, **kwargs):
        raise AssertionError("the offsets-free encode went through the tokenizer's call")

    monkeypatch.setattr(PreTrainedTokenizerBase, "__call__", _no_call)
    for text in _TEXTS:
        with subtests.test(text[:24]):
            assert encode_text(tokenizer, text).tolist() == reference[text]


def test_truncation_and_padding_left_by_an_earlier_call_do_not_reach_the_ids():
    tokenizer = _bpe_tokenizer()
    long_text, short_text = _TEXTS[-1], "a"
    reference = {text: _transformers_ids(_bpe_tokenizer(), text) for text in (long_text, short_text)}

    tokenizer(long_text, truncation=True, max_length=8, padding="max_length")
    backend = tokenizer.backend_tokenizer
    assert backend.truncation is not None and backend.padding is not None

    assert encode_text(tokenizer, long_text).tolist() == reference[long_text]
    assert encode_text(tokenizer, short_text).tolist() == reference[short_text]


def test_split_special_tokens_reaches_the_backend_in_both_directions():
    tokenizer = _bpe_tokenizer()
    text = "text before </s> and <s> text after"
    whole = _transformers_ids(_bpe_tokenizer(), text)
    splitter = _bpe_tokenizer()
    splitter.split_special_tokens = True
    split = _transformers_ids(splitter, text)
    assert tokenizer.eos_token_id in whole and tokenizer.eos_token_id not in split

    tokenizer.split_special_tokens = True
    assert encode_text(tokenizer, text).tolist() == split
    tokenizer.split_special_tokens = False
    assert encode_text(tokenizer, text).tolist() == whole


class _ReversingTokenizer(PreTrainedTokenizerFast):
    """A fast tokenizer whose own ``_encode_plus`` changes the ids, as CodeLlama's infilling one does."""

    def _encode_plus(self, *args, **kwargs):
        encoded = super()._encode_plus(*args, **kwargs)
        encoded["input_ids"] = encoded["input_ids"][::-1]
        return encoded


def test_a_fast_tokenizer_with_its_own_encode_takes_its_own_call():
    stock = _bpe_tokenizer()
    reversing = _ReversingTokenizer(tokenizer_object=stock.backend_tokenizer, eos_token="</s>", unk_token="<unk>")
    text = _CORPUS[0]
    assert encode_text(reversing, text).tolist() == _transformers_ids(stock, text)[::-1]


class _RecordingGigatoken:
    """Stands in for the optional package: its encoder records each call and returns ids no HF tokenizer gives."""

    ids = [7, 7, 7]

    def __init__(self):
        self.calls = []
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                pass

            def as_hf(self):
                def _encode(text, **kwargs):
                    outer.calls.append((text, kwargs))
                    return {"input_ids": list(outer.ids)}

                return _encode

        self.Tokenizer = Tokenizer


def test_the_gigatoken_proxy_takes_its_own_call_although_it_reports_the_fast_class(monkeypatch):
    fake = _RecordingGigatoken()
    monkeypatch.setattr(tokenizer_backend, "gigatoken", fake)
    proxy = GigatokenTokenizerProxy(_bpe_tokenizer())
    assert isinstance(proxy, PreTrainedTokenizerFast)

    assert encode_text(proxy, "some text").tolist() == fake.ids
    assert fake.calls == [("some text", {"add_special_tokens": False, "truncation": False})]


# One code point each that Unicode assigned after 3.2: an emoji, a Malayalam and a Lao sign whose combining classes the
# two encoders' NFC tables disagree on, and one no Unicode table of Python assigns yet.
_LATER_CODE_POINTS = ("\U0001f680", "\u0d3c", "\u0eba", "\u0cdc")
_STABLE_TEXTS = (
    "plain ASCII text, 12345",
    "Ünïcodé — “quotes” … 中文 한국어 العربية हिन्दी",
    "text before </s> and <s> after",
)


class _RecordingEncoder:
    """Stands in for the gigatoken package: its encoder gives the tokenizer's own ids and records each text, gives
    other ids for a text in ``wrong``, and cannot load any tokenizer when ``loads`` is off."""

    def __init__(self, wrong: tuple[str, ...] = (), loads: bool = True):
        self.calls: list[str] = []
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                if not loads:
                    raise ValueError("unsupported tokenizer model")
                self.hf = hf

            def encode(self, text):
                outer.calls.append(text)
                ids = self.hf.backend_tokenizer.encode(text, add_special_tokens=False).ids
                return np.asarray(ids[::-1] + [0] if text in wrong else ids, dtype=np.uint32)

        self.Tokenizer = Tokenizer


def _encoder_reports(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("Raw text of")]


def test_a_document_of_stable_code_points_is_encoded_by_gigatoken_and_any_other_by_the_backend(monkeypatch, caplog):
    fake = _RecordingEncoder()
    monkeypatch.setattr(tokenizer_backend, "gigatoken", fake)
    tokenizer = _bpe_tokenizer()
    with caplog.at_level(logging.INFO, logger=tokenizer_backend.__name__):
        encode_text(tokenizer, "a")
    assert len(_encoder_reports(caplog)) == 1 and "is encoded by gigatoken (ids verified on" in caplog.text
    fake.calls.clear()

    later = [f"text with {char} inside" for char in _LATER_CODE_POINTS]
    for text in (*_STABLE_TEXTS, *later):
        assert encode_text(tokenizer, text).tolist() == _transformers_ids(_bpe_tokenizer(), text)
    assert fake.calls == list(_STABLE_TEXTS)


def test_gigatoken_gives_the_ids_of_the_tokenizer_call():
    """The real package, where the image ships it: its ids are the tokenizer's on stable text."""
    pytest.importorskip("gigatoken")
    tokenizer = _bpe_tokenizer()
    assert tokenizer_backend._find_text_encoder(tokenizer) is not None
    for text in (*_TEXTS, *_STABLE_TEXTS):
        ids = encode_text(tokenizer, text)
        assert ids.dtype == np.int32 and ids.tolist() == _transformers_ids(_bpe_tokenizer(), text)


@pytest.mark.parametrize("text", ["a\ud800b", "\udfff"], ids=["inside", "alone"])
def test_a_lone_surrogate_raises_as_the_backend_raises_it_and_never_reaches_gigatoken(monkeypatch, text):
    fake = _RecordingEncoder()
    monkeypatch.setattr(tokenizer_backend, "gigatoken", fake)
    tokenizer = _bpe_tokenizer()
    encode_text(tokenizer, "a")
    fake.calls.clear()
    with pytest.raises(TypeError):
        _bpe_tokenizer().backend_tokenizer.encode_batch_fast([text], add_special_tokens=False)
    with pytest.raises(TypeError):
        encode_text(tokenizer, text)
    assert fake.calls == []


def test_split_special_tokens_keeps_the_backend_encode(monkeypatch):
    """gigatoken reads ``</s>`` inside the text as the token, which a splitting tokenizer does not."""
    fake = _RecordingEncoder()
    monkeypatch.setattr(tokenizer_backend, "gigatoken", fake)
    tokenizer = _bpe_tokenizer()
    tokenizer.split_special_tokens = True
    text = _STABLE_TEXTS[2]
    assert tokenizer.eos_token_id not in encode_text(tokenizer, text).tolist()
    assert fake.calls == []


@pytest.mark.parametrize(
    ("package", "flag", "reason"),
    [
        (None, None, "the gigatoken package is not installed"),
        (_RecordingEncoder(), "0", "HALO_GIGATOKEN_TEXT_ENCODE is off"),
        (
            _RecordingEncoder(loads=False),
            None,
            "gigatoken cannot encode with it (ValueError: unsupported tokenizer model)",
        ),
        (
            _RecordingEncoder(wrong=tokenizer_backend._PROBE_TEXTS[:1]),
            None,
            "gigatoken's ids differ on the probe 'The quick",
        ),
    ],
    ids=["absent", "switched-off", "cannot-load", "differs-on-a-probe"],
)
def test_a_tokenizer_gigatoken_cannot_serve_keeps_its_own_encode_and_says_why(
    monkeypatch, caplog, package, flag, reason
):
    monkeypatch.setattr(tokenizer_backend, "gigatoken", package)
    if flag is not None:
        monkeypatch.setenv("HALO_GIGATOKEN_TEXT_ENCODE", flag)
    tokenizer = _bpe_tokenizer()
    if package is not None:
        package.calls.clear()
    with caplog.at_level(logging.INFO, logger=tokenizer_backend.__name__):
        for text in _STABLE_TEXTS:
            assert encode_text(tokenizer, text).tolist() == _transformers_ids(_bpe_tokenizer(), text)
    reports = _encoder_reports(caplog)
    assert len(reports) == 1 and "is encoded by the tokenizer itself" in reports[0] and reason in reports[0]
    assert package is None or not set(package.calls) & set(_STABLE_TEXTS)


def test_a_checked_document_with_other_ids_raises(monkeypatch):
    checked = "x" * tokenizer_backend._TEXT_ENCODE_CHECK_STRIDE
    monkeypatch.setattr(tokenizer_backend, "gigatoken", _RecordingEncoder(wrong=(checked,)))
    with pytest.raises(RuntimeError, match="gigatoken's ids differ.*HALO_GIGATOKEN_TEXT_ENCODE=0"):
        encode_text(_bpe_tokenizer(), checked)


@pytest.mark.parametrize("num_proc", [1, 2])
def test_the_bake_rows_are_the_ids_of_the_tokenizer_call_at_any_worker_count(tmp_path, monkeypatch, num_proc):
    """Through the pickled map workers and the forked one-pass workers, over documents on both sides of the guard."""
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    texts = [
        f"{_CORPUS[index % 4]} {index} {_LATER_CODE_POINTS[index % 4] if index % 3 == 0 else '—'}"
        for index in range(2300)
    ]
    tokenizer, plain = _bpe_tokenizer(), _bpe_tokenizer()
    reference = [[*_transformers_ids(plain, text), plain.eos_token_id] for text in texts]
    config = {"model_name_or_path": "fake/model", "mode": "text", "max_length": 4096, "num_proc": num_proc}

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, PreprocessingConfig(**config))
    assert tokenized["input_ids"] == reference

    packed = tokenize_and_pack_text(
        Dataset.from_dict({"text": texts}), tokenizer, PreprocessingConfig(**config, pack_sequences=True)
    )
    assert sum(len(row) for row in packed["input_ids"]) == sum(len(row) for row in reference)
    assert sorted(map(tuple, _documents(packed))) == sorted(map(tuple, reference))


def _documents(packed) -> list[list[int]]:
    """The documents of packed rows, cut back at their ``seq_lengths``."""
    documents = []
    for ids, lengths in zip(packed["input_ids"], packed["seq_lengths"], strict=True):
        start = 0
        for length in lengths:
            documents.append(ids[start : start + length])
            start += length
    return documents


def _encode_in_forked_worker() -> tuple[bool, list[list[int]]]:
    tokenizer, texts = _forked_work["tokenizer"], _forked_work["texts"]
    inherited = tokenizer in tokenizer_backend._text_encoders
    return inherited, [encode_text(tokenizer, text).tolist() for text in texts]


def test_a_forked_worker_encodes_with_the_gigatoken_encoder_its_parent_warmed():
    """The real package: a worker forked after the warm takes the parent's encoder and does not hang on it."""
    pytest.importorskip("gigatoken")
    tokenizer = _bpe_tokenizer()
    warm_text_encoder(tokenizer)
    assert tokenizer_backend._text_encoders[tokenizer] is not None
    texts = (*_TEXTS, *_STABLE_TEXTS)
    _forked_work.update(tokenizer=tokenizer, texts=texts)
    with multiprocess.get_context("fork").Pool(1) as pool:
        inherited, ids = pool.apply_async(_encode_in_forked_worker).get(timeout=120)
    assert inherited
    assert ids == [_transformers_ids(_bpe_tokenizer(), text) for text in texts]


@pytest.mark.parametrize("pack_sequences", [True, False], ids=["one-pass", "tokenize-map"])
def test_a_text_bake_builds_the_encoder_and_the_code_point_table_once_before_its_forked_workers(
    tmp_path, monkeypatch, pack_sequences
):
    builds = tmp_path / "builds"
    fake = _RecordingEncoder()

    class _RecordedTokenizer(fake.Tokenizer):
        def __init__(self, hf):
            with builds.open("a") as handle:
                handle.write(f"encoder {os.getpid()}\n")
            super().__init__(hf)

    @functools.cache
    def _recorded_table():
        with builds.open("a") as handle:
            handle.write(f"table {os.getpid()}\n")
        return stable_table()

    stable_table = tokenizer_backend._stable_code_points.__wrapped__
    fake.Tokenizer = _RecordedTokenizer
    monkeypatch.setattr(tokenizer_backend, "gigatoken", fake)
    monkeypatch.setattr(tokenizer_backend, "_stable_code_points", _recorded_table)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    texts = [f"{_CORPUS[index % 4]} {index} {_LATER_CODE_POINTS[index % 4]}" for index in range(2300)]
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=4096, num_proc=2, pack_sequences=pack_sequences
    )
    bake = tokenize_and_pack_text if pack_sequences else tokenize_dataset
    held = multiprocess.get_start_method(allow_none=True)
    multiprocess.set_start_method("fork", force=True)
    try:
        baked = bake(Dataset.from_dict({"text": texts}), _bpe_tokenizer(), config)
    finally:
        multiprocess.set_start_method(held, force=True)

    plain = _bpe_tokenizer()
    reference = [[*_transformers_ids(plain, text), plain.eos_token_id] for text in texts]
    documents = _documents(baked) if pack_sequences else baked["input_ids"]
    assert sorted(map(tuple, documents)) == sorted(map(tuple, reference))
    assert builds.read_text().split("\n")[:-1] == [f"encoder {os.getpid()}", f"table {os.getpid()}"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
