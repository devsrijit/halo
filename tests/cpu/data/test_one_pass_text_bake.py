#!/usr/bin/env python
"""A packed raw-text bake tokenizes and packs in one pass. Its rows are the rows of the two-stage bake (the tokenize
map, then the pack), at any worker count, and a split it cannot take falls back to the two stages."""

import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pytest
from datasets import Dataset, load_from_disk

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.text_rows import find_kept_text_rows
from halo.data.preprocessed import preparation
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_and_pack_text, tokenize_dataset
from tests.common.tiny_models import word_level_tokenizer

_WORDS = [f"w{index}" for index in range(50)]
# The rows the packer takes as one unit.
_BATCH = 1000


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the pass under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _document(index: int) -> str:
    """A text whose ids name ``index`` and whose length changes from row to row, so a moved row or batch shows. Some
    pass ``max_length``, so that the strategies give different rows."""
    return " ".join(f"w{(index + step) % 50}" for step in range(1 + index % 23))


def _config(**overrides) -> PreprocessingConfig:
    values = {
        "model_name_or_path": "fake/model",
        "mode": "text",
        "max_length": 16,
        "pack_sequences": True,
        "packing_strategy": "bfd",
    }
    return PreprocessingConfig(**{**values, **overrides})


def _dirty_texts(count: int) -> list[str | None]:
    texts: list[str | None] = [_document(index) for index in range(count)]
    for index in range(0, count, 37):
        texts[index] = ""
    for index in range(5, count, 53):
        texts[index] = None
    return texts


def _two_stage_rows(dataset: Dataset, tokenizer, config: PreprocessingConfig) -> dict[str, list]:
    tokenized = tokenize_dataset(dataset, tokenizer, config)
    packed = coordinated_pack(tokenized, config.max_length, config.packing_strategy, num_proc=1)
    return packed.to_dict()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("num_proc", [1, 3])
def test_the_one_pass_rows_are_the_two_stage_rows(strategy, num_proc):
    """Over three pack batches with rejected rows among them: the batches are cut from the kept rows, as the pack
    cuts them."""
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"id": list(range(2 * _BATCH + 350)), "text": _dirty_texts(2 * _BATCH + 350)})
    config = _config(packing_strategy=strategy, num_proc=num_proc)

    packed = tokenize_and_pack_text(dataset, tokenizer, config)

    reference = _two_stage_rows(dataset, tokenizer, _config(packing_strategy=strategy, num_proc=1))
    assert packed.column_names == ["input_ids", "seq_lengths"]
    assert packed.to_dict() == reference
    two_stage = coordinated_pack(tokenize_dataset(dataset, tokenizer, config), 16, strategy, num_proc=1)
    assert packed.features == two_stage.features


def test_the_strategies_give_different_rows_from_one_cache_directory():
    """Each strategy has its own cache name, so a second strategy never reads the rows of the first."""
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": _dirty_texts(_BATCH + 200)})

    rows = {
        strategy: tokenize_and_pack_text(dataset, tokenizer, _config(packing_strategy=strategy, num_proc=1)).to_dict()
        for strategy in ("bfd", "bfd_split")
    }

    assert rows["bfd"] != rows["bfd_split"]
    for strategy, packed in rows.items():
        assert packed == _two_stage_rows(dataset, tokenizer, _config(packing_strategy=strategy, num_proc=1))


def _scrubbed(value):
    """``value`` without the entries that name a launch and not the baked rows."""
    if isinstance(value, dict):
        return {key: _scrubbed(item) for key, item in value.items() if key not in ("_fingerprint", "created_at")}
    return [_scrubbed(item) for item in value] if isinstance(value, list) else value


def _artifact_files(root: Path) -> dict[str, object]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.suffix == ".arrow":
            files[str(path.relative_to(root))] = pa.ipc.open_stream(path).read_all().to_pydict()
        elif path.suffix == ".json":
            files[str(path.relative_to(root))] = _scrubbed(json.loads(path.read_text()))
    return files


@pytest.mark.parametrize("num_proc", [1, 2])
def test_the_saved_artifact_equals_the_two_stage_artifact_file_by_file(tmp_path, monkeypatch, num_proc):
    """From a file-backed input with a format, read through the indices mapping of a shuffled test split: the rows,
    the state files (they record the format) and the stamp are equal."""
    Dataset.from_dict({"text": _dirty_texts(2 * _BATCH + 350)}).save_to_disk(str(tmp_path / "source"))
    source = load_from_disk(str(tmp_path / "source")).with_format("numpy").train_test_split(test_size=0.2, seed=0)
    tokenizer = word_level_tokenizer(_WORDS)
    config = _config(num_proc=num_proc)

    preprocess_dataset(source, tokenizer, config, output_dir=str(tmp_path / "one-pass"))
    monkeypatch.setattr(preparation, "tokenize_and_pack_text", lambda *args, **kwargs: None)
    preprocess_dataset(source, tokenizer, config, output_dir=str(tmp_path / "two-stage"))

    one_pass, two_stage = _artifact_files(tmp_path / "one-pass"), _artifact_files(tmp_path / "two-stage")
    assert list(one_pass) == list(two_stage)
    assert any(name.endswith("state.json") for name in one_pass)
    for name, content in two_stage.items():
        assert one_pass[name] == content, name


def test_the_bake_takes_the_one_pass_and_runs_no_second_stage(monkeypatch):
    def _no_second_stage(*args, **kwargs):
        raise AssertionError("the packed raw-text bake ran a separate tokenize or pack stage")

    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": _dirty_texts(_BATCH + 200)})
    reference = _two_stage_rows(dataset, tokenizer, _config(num_proc=1))
    monkeypatch.setattr(preparation, "tokenize_dataset", _no_second_stage)
    monkeypatch.setattr(preparation, "coordinated_pack", _no_second_stage)

    baked = preprocess_dataset(dataset, tokenizer, _config(num_proc=2))

    assert baked["train"].to_dict() == reference
    assert baked["metadata"].total_train_examples == len(reference["input_ids"])


@pytest.mark.parametrize(
    ("overrides", "column"),
    [
        ({"append_eos": False}, {"text": ["w1 w2", "w3"]}),
        ({"pack_sequences": False}, {"text": ["w1 w2", "w3"]}),
        ({}, {"text": [1, 2, 3]}),
        ({}, {"body": ["w1 w2", "w3"]}),
    ],
    ids=["no-eos", "not-packed", "integers", "absent-column"],
)
def test_a_split_whose_kept_rows_do_not_show_before_tokenization_is_left_to_the_two_stages(overrides, column):
    dataset = Dataset.from_dict(column)
    assert tokenize_and_pack_text(dataset, word_level_tokenizer(_WORDS), _config(num_proc=1, **overrides)) is None


def test_a_tokenizer_without_an_eos_is_left_to_the_two_stages():
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.eos_token = None
    dataset = Dataset.from_dict({"text": ["w1 w2", "w3"]})
    assert tokenize_and_pack_text(dataset, tokenizer, _config(num_proc=1)) is None


def test_the_kept_rows_are_the_non_empty_strings_in_order():
    """A text of one character or of one space is kept: the batch processor drops only the empty string."""
    texts = ["w1", "", None, "w2 w3", "x", " ", "", "w4"]
    kept = find_kept_text_rows(Dataset.from_dict({"id": list(range(8)), "text": texts}), "text")
    assert kept[:].column_names == ["text"]
    assert kept[:]["text"].to_pylist() == ["w1", "w2 w3", "x", " ", "w4"]


def test_a_split_that_keeps_no_row_is_refused_as_the_two_stages_refuse_it():
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped during tokenization \(3"):
        tokenize_and_pack_text(dataset, word_level_tokenizer(_WORDS), _config(num_proc=1))


def test_a_cached_pass_is_read_back_and_not_run_again(monkeypatch):
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": _dirty_texts(_BATCH + 200)})
    first = tokenize_and_pack_text(dataset, tokenizer, _config(num_proc=1)).to_dict()

    def _no_second_run(start):
        raise AssertionError("the pass ran again over a cache file of its own key")

    monkeypatch.setattr(coordinated_map, "_tokenize_and_pack_batch", _no_second_run)
    assert tokenize_and_pack_text(dataset, tokenizer, _config(num_proc=1)).to_dict() == first


def test_a_worker_that_dies_raises_and_does_not_hang(monkeypatch):
    def _die(start):
        os._exit(1)

    monkeypatch.setattr(coordinated_map, "_tokenize_and_pack_batch", _die)
    dataset = Dataset.from_dict({"text": [_document(index) for index in range(2 * _BATCH)]})
    with pytest.raises(RuntimeError, match="A tokenize-and-pack worker died"):
        tokenize_and_pack_text(dataset, word_level_tokenizer(_WORDS), _config(num_proc=2))


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_batch_that_raises_raises_its_error_and_leaves_no_file(tmp_path, monkeypatch, num_proc):
    def _refuse(start):
        raise ValueError(f"no batch at {start}")

    monkeypatch.setattr(coordinated_map, "_tokenize_and_pack_batch", _refuse)
    dataset = Dataset.from_dict({"text": [_document(index) for index in range(2 * _BATCH)]})
    with pytest.raises(ValueError, match="no batch at 0"):
        tokenize_and_pack_text(dataset, word_level_tokenizer(_WORDS), _config(num_proc=num_proc))
    assert not [path for path in (tmp_path / "hf_datasets").rglob("*") if path.is_file()]


def test_a_slow_batch_holds_back_the_batches_behind_it(tmp_path, monkeypatch):
    """The parent keeps at most a window of batches, so the workers stop while the first batch is not written."""
    pack_batch = coordinated_map._tokenize_and_pack_batch

    def _slow_first(start):
        if start == 0:
            time.sleep(2)
        packed = pack_batch(start)
        (tmp_path / f"done-{start}").write_text(str(time.time()))
        return packed

    monkeypatch.setattr(coordinated_map, "_tokenize_and_pack_batch", _slow_first)
    dataset = Dataset.from_dict({"text": [_document(index) for index in range(40 * _BATCH)]})

    packed = tokenize_and_pack_text(dataset, word_level_tokenizer(_WORDS), _config(num_proc=2))

    done = {int(path.name[5:]): float(path.read_text()) for path in tmp_path.glob("done-*")}
    assert len(done) == 40
    # The window is 4 batches per worker, the slow one among them.
    assert sum(ended < done[0] for ended in done.values()) <= 7
    assert len(packed) == len(coordinated_pack(tokenize_dataset(dataset, word_level_tokenizer(_WORDS), _config()), 16))


def test_a_split_that_keeps_the_two_stages_says_why(caplog):
    dataset = Dataset.from_dict({"text": ["w1 w2", "w3"]})
    with caplog.at_level("INFO", logger="halo.data.preprocessed.tokenization"):
        assert tokenize_and_pack_text(dataset, word_level_tokenizer(_WORDS), _config(append_eos=False)) is None
    assert "tokenized and packed in two stages" in caplog.text


def _keep_one_row(batch: dict[str, list]) -> pa.Table:
    return pa.table({"input_ids": pa.array([[1]], type=pa.list_(pa.int32()))})


def test_a_batch_that_loses_a_row_is_refused():
    """The batches are the packer's only while each text row gives one document."""
    dataset = Dataset.from_dict({"text": ["w1", "w2"]})
    with pytest.raises(RuntimeError, match="tokenized to 1 documents from 2 text rows"):
        coordinated_map.coordinated_tokenize_and_pack(dataset, _keep_one_row, seq_length=16, num_proc=1)


def test_scratch_dataset_maps_skips_cache_key_hashing(tmp_path, monkeypatch):
    """Inside ``scratch_dataset_maps`` every output lives in a fresh directory removed on exit, so hashing the
    tokenizer and callable to name a reusable cache file is skipped."""
    tokenizer = word_level_tokenizer(_WORDS)
    dataset = Dataset.from_dict({"text": [_document(index) for index in range(16)]})
    reference = _two_stage_rows(dataset, tokenizer, _config(num_proc=1))

    def _no_hash(*args, **kwargs):
        raise AssertionError("map_cache_file_name ran inside scratch_dataset_maps")

    monkeypatch.setattr(coordinated_map, "map_cache_file_name", _no_hash)
    with coordinated_map.scratch_dataset_maps(str(tmp_path / "scratch")):
        packed = tokenize_and_pack_text(dataset, tokenizer, _config(num_proc=1))
        tokenized = tokenize_dataset(dataset, tokenizer, _config(pack_sequences=False, num_proc=1))

    assert packed.to_dict() == reference
    assert len(tokenized) == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
