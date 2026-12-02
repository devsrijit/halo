#!/usr/bin/env python
"""``encode_text`` gives the ids of the transformers call for every tokenizer: a stock fast tokenizer through its
backend's offsets-free encode, any other through its own call."""

import pytest
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, encode_text

_CORPUS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Packing keeps a document boundary where the end of sequence token sits.",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
)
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
            assert encode_text(tokenizer, text) == reference[text]


def test_truncation_and_padding_left_by_an_earlier_call_do_not_reach_the_ids():
    tokenizer = _bpe_tokenizer()
    long_text, short_text = _TEXTS[-1], "a"
    reference = {text: _transformers_ids(_bpe_tokenizer(), text) for text in (long_text, short_text)}

    tokenizer(long_text, truncation=True, max_length=8, padding="max_length")
    backend = tokenizer.backend_tokenizer
    assert backend.truncation is not None and backend.padding is not None

    assert encode_text(tokenizer, long_text) == reference[long_text]
    assert encode_text(tokenizer, short_text) == reference[short_text]


def test_split_special_tokens_reaches_the_backend_in_both_directions():
    tokenizer = _bpe_tokenizer()
    text = "text before </s> and <s> text after"
    whole = _transformers_ids(_bpe_tokenizer(), text)
    splitter = _bpe_tokenizer()
    splitter.split_special_tokens = True
    split = _transformers_ids(splitter, text)
    assert tokenizer.eos_token_id in whole and tokenizer.eos_token_id not in split

    tokenizer.split_special_tokens = True
    assert encode_text(tokenizer, text) == split
    tokenizer.split_special_tokens = False
    assert encode_text(tokenizer, text) == whole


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
    assert encode_text(reversing, text) == _transformers_ids(stock, text)[::-1]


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

    assert encode_text(proxy, "some text") == fake.ids
    assert fake.calls == [("some text", {"add_special_tokens": False, "truncation": False})]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
