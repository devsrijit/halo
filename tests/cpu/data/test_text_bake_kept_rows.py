#!/usr/bin/env python
"""The raw-text bake maps each batch to its kept rows: it writes no rejection row and runs no filter pass, and its
rows are the ones a per-document tokenizer call gives, in the corpus order."""

import logging

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.tiny_models import word_level_tokenizer

_WORDS = [f"w{index}" for index in range(50)]
# datasets' default map batch and writer batch.
_BATCH = 1000
_PER_WORKER = _BATCH + 100


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _document(index: int) -> str:
    """A text whose ids name ``index``, so a moved or swapped row shows."""
    return f"w{index % 50} w{index // 50 % 50} w{index // 2500 % 50}"


def _config(**overrides) -> PreprocessingConfig:
    return PreprocessingConfig(**{"model_name_or_path": "fake/model", "mode": "text", "max_length": 16, **overrides})


def _reference_rows(tokenizer, texts, *, max_length: int, append_eos: bool = True, truncate: bool = True):
    """What the bake must hold: per kept document, the tokenizer's own ids, cut to leave room for EOS, then EOS."""
    rows = []
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if truncate:
            ids = ids[: max_length - append_eos]
        if append_eos:
            ids = [*ids, tokenizer.eos_token_id]
        if ids:
            rows.append(ids)
    return rows


@pytest.mark.parametrize("num_proc", [1, 2])
def test_empty_and_non_string_rows_are_dropped_and_the_rest_keep_their_order(num_proc):
    tokenizer = word_level_tokenizer(_WORDS)
    texts = [_document(index) for index in range(40)]
    for index in (0, 7, 8, 39):
        texts[index] = ""
    for index in (3, 20):
        texts[index] = None
    dataset = Dataset.from_dict({"id": list(range(40)), "text": texts})

    tokenized = tokenize_dataset(dataset, tokenizer, _config(num_proc=num_proc))

    reference = _reference_rows(tokenizer, texts, max_length=16)
    assert len(reference) == 34
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    assert tokenized["input_ids"] == reference
    assert tokenized["attention_mask"] == [[1] * len(row) for row in reference]


@pytest.mark.parametrize(
    "rejected",
    [_BATCH + 50, _PER_WORKER, _PER_WORKER + _BATCH + 50],
    ids=["first-batch-of-a-worker", "whole-share-of-a-worker", "first-worker-and-a-batch-of-the-second"],
)
def test_a_worker_that_keeps_no_row_at_first_writes_the_schema_of_the_others(rejected):
    """A batch with no kept row carries the column types, so the worker's later rows, and the other worker's, cast."""
    tokenizer = word_level_tokenizer(_WORDS)
    texts = [""] * rejected + [_document(index) for index in range(rejected, 2 * _PER_WORKER)]
    dataset = Dataset.from_dict({"text": texts})

    tokenized = tokenize_dataset(dataset, tokenizer, _config(num_proc=2))

    assert tokenized["input_ids"] == _reference_rows(tokenizer, texts, max_length=16)
    schema = tokenized.data.schema
    assert schema.field("input_ids").type == pa.list_(pa.int32())
    assert schema.field("attention_mask").type == pa.list_(pa.int8())


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_split_that_keeps_no_row_is_refused(num_proc):
    dataset = Dataset.from_dict({"text": [""] * (2 * _PER_WORKER)})
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped during tokenization \(2200"):
        tokenize_dataset(dataset, word_level_tokenizer(_WORDS), _config(num_proc=num_proc))


@pytest.mark.parametrize("column", [{"text": [1, 2, 3]}, {"body": ["w1 w2", "w3", "w4"]}], ids=["integers", "absent"])
def test_a_text_field_that_names_no_text_is_refused(column):
    """A wrong ``text_field`` reads as every row rejected, which names the field to check."""
    with pytest.raises(ValueError, match="check conversation_field / text_field"):
        tokenize_dataset(Dataset.from_dict(column), word_level_tokenizer(_WORDS), _config(num_proc=1))


def test_the_report_counts_the_rows_the_map_dropped(caplog):
    dataset = Dataset.from_dict({"text": ["w1 w2", "", "w3", None, "w4"]})
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.rejected_rows"):
        tokenize_dataset(dataset, word_level_tokenizer(_WORDS), _config(num_proc=1))
    reports = [record.getMessage() for record in caplog.records if "rejected during" in record.getMessage()]
    assert reports == [
        "Filtered out 2/5 examples (40.0%) rejected during tokenization of 'train' (rows over max_length=16)"
    ]


def test_a_packed_bake_stores_no_attention_mask_and_runs_no_filter(monkeypatch):
    """The packer drops the mask, so the tokenize stage never writes it, and the overflow stays for the strategy."""

    def _no_filter(*args, **kwargs):
        raise AssertionError("the raw-text bake ran a filter pass")

    monkeypatch.setattr(tokenization, "coordinated_filter", _no_filter)
    tokenizer = word_level_tokenizer(_WORDS)
    texts = ["", *(_document(index) for index in range(30)), None, " ".join(_WORDS[:12])]
    dataset = Dataset.from_dict({"text": texts})
    config = _config(max_length=8, pack_sequences=True, packing_strategy="bfd_split", num_proc=1)

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    reference = _reference_rows(tokenizer, texts, max_length=8, truncate=False)
    assert tokenized.column_names == ["input_ids"]
    assert tokenized["input_ids"] == reference
    assert len(reference[-1]) == 13

    packed = preprocess_dataset(dataset, tokenizer, config)["train"]
    packed_reference = coordinated_pack(Dataset.from_dict({"input_ids": reference}), 8, "bfd_split", num_proc=1)
    assert packed.column_names == ["input_ids", "seq_lengths"]
    assert packed.to_dict() == packed_reference.to_dict()


def test_an_unpacked_row_is_cut_before_its_eos_and_carries_an_all_ones_mask():
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": [" ".join(_WORDS[:6]), "w7"]})

    tokenized = tokenize_dataset(dataset, tokenizer, _config(max_length=4, num_proc=1))

    eos = tokenizer.eos_token_id
    assert tokenized["input_ids"] == [[*tokenizer.convert_tokens_to_ids(_WORDS[:3]), eos], [9, eos]]
    assert tokenized["attention_mask"] == [[1, 1, 1, 1], [1, 1]]


def test_a_text_that_tokenizes_to_nothing_is_dropped_unless_eos_fills_the_row():
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": ["w1 w2", "   ", "\n", "w3"]})

    without_eos = tokenize_dataset(dataset, tokenizer, _config(append_eos=False, num_proc=1))
    with_eos = tokenize_dataset(dataset, tokenizer, _config(num_proc=1))

    assert without_eos["input_ids"] == [[3, 4], [5]]
    assert with_eos["input_ids"] == [[3, 4, 1], [1], [1], [5, 1]]


def test_every_knob_of_the_text_processor_enters_the_cache_name(subtests):
    """The map's cache name reads the processor's closure: a knob it missed would serve another bake's rows."""
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": ["w1"]})
    knobs = {"max_length": 16, "text_field": "text", "append_eos": True, "truncate": True, "attention_mask": True}

    def cache_name(**changed) -> str:
        processor = build_text_batch_processor(tokenizer, **{**knobs, **changed})
        return map_cache_file_name("map", processor, dataset, "tokenizing train", {"batched": True})

    changes = {"max_length": 32, "text_field": "body", "append_eos": False, "truncate": False, "attention_mask": False}
    assert changes.keys() == knobs.keys()
    for knob, value in changes.items():
        with subtests.test(knob):
            assert cache_name(**{knob: value}) != cache_name()
    with subtests.test("tokenizer"):
        other = build_text_batch_processor(word_level_tokenizer(_WORDS[:10]), **knobs)
        assert map_cache_file_name("map", other, dataset, "tokenizing train", {"batched": True}) != cache_name()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
