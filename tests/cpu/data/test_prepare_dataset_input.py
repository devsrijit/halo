#!/usr/bin/env python3
"""``prepare_dataset.py``'s input load: a packed raw-text bake reads a local Parquet file into memory while the
tokenizer loads, and publishes what the ``datasets`` Parquet builder's copy of it would bake."""

import json
import logging
import os
import threading
import types
from pathlib import Path

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import arrow_dataset, load_from_disk

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments
from tests.common.tiny_models import word_level_tokenizer

_WORDS = ("doc", *(str(i) for i in range(32)))


def _parquet(tmp_path) -> str:
    path = str(tmp_path / "input.parquet")
    texts = [" ".join(["doc", str(i % 32)] * (1 + i % 5)) for i in range(40)]
    texts[7] = ""  # a row the bake drops, so the kept rows are a selection of the input's
    pq.write_table(pa.table({"id": [f"row-{i}" for i in range(40)], "text": texts}), path)
    return path


def _config(tokenizer_dir: str, **overrides) -> PreprocessingConfig:
    fields = {"mode": "text", "max_length": 16, "pack_sequences": True, "num_proc": 1} | overrides
    return PreprocessingConfig(model_name_or_path=tokenizer_dir, **fields)


def _published(output: str) -> dict:
    files = {}
    for path in sorted(Path(output).rglob("*.json")):
        content = json.loads(path.read_text())
        content.pop("_fingerprint", None)
        content.pop("created_at", None)
        files[str(path.relative_to(output))] = content
    return {"rows": load_from_disk(output)["train"].to_dict(), "files": files}


def _bake(tmp_path, monkeypatch, name: str, in_memory: bool) -> dict:
    tokenizer_dir = str(tmp_path / "tokenizer")
    if not os.path.exists(tokenizer_dir):
        word_level_tokenizer(_WORDS).save_pretrained(tokenizer_dir)
        with open(os.path.join(tokenizer_dir, "config.json"), "w") as f:
            json.dump({"model_type": "qwen3"}, f)
    cache = tmp_path / f"{name}-cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    # datasets latches the env at import, and load_dataset reads its own copy.
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", cache)
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool, "is_in_memory_input", lambda args, config: in_memory)
    output = str(tmp_path / name)
    args = PrepareDatasetArguments(input=_parquet(tmp_path), output=output)
    prepare_dataset_tool.run_dataset_preparation(args, _config(tokenizer_dir))
    return _published(output)


def test_the_in_memory_read_bakes_the_datasets_copys_rows_beside_the_tokenizer_load_and_encoder_warm(
    tmp_path, monkeypatch
):
    through_datasets = _bake(tmp_path, monkeypatch, "datasets", in_memory=False)
    # Each load waits for the other at the barrier, so the bake passes only while the two run at the same time.
    meeting = threading.Barrier(2, timeout=20)
    real_tokenizer, real_input = prepare_dataset_tool.load_tokenizer, prepare_dataset_tool.load_input_dataset

    def _load_tokenizer(config):
        meeting.wait()
        return real_tokenizer(config)

    warmed = threading.Event()
    real_warm = prepare_dataset_tool.warm_text_encoder

    def _warm(tokenizer):
        real_warm(tokenizer)
        warmed.set()

    def _load_input(args, *, in_memory):
        assert in_memory
        meeting.wait()
        assert warmed.wait(timeout=20), "the text encoder was not warmed while the input loaded"
        return real_input(args, in_memory=in_memory)

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _load_tokenizer)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _load_input)
    monkeypatch.setattr(prepare_dataset_tool, "warm_text_encoder", _warm)
    assert _bake(tmp_path, monkeypatch, "in-memory", in_memory=True) == through_datasets
    copies = {name: sorted(os.listdir(tmp_path / f"{name}-cache")) for name in ("datasets", "in-memory")}
    assert "parquet" in copies["datasets"]
    assert [entry for entry in copies["in-memory"] if not entry.endswith(".lock")] == [], copies


def test_the_in_memory_read_fingerprints_the_file_and_not_its_rows(tmp_path, monkeypatch):
    path = _parquet(tmp_path)
    monkeypatch.setattr(arrow_dataset, "generate_fingerprint", lambda dataset: pytest.fail("the table was hashed"))

    dataset = prepare_dataset_tool.load_parquet_in_memory(path)

    assert dataset.data.table.equals(pq.read_table(path))
    assert dataset._fingerprint == prepare_dataset_tool.load_parquet_in_memory(path)._fingerprint
    os.utime(path, ns=(0, 0))
    assert dataset._fingerprint != prepare_dataset_tool.load_parquet_in_memory(path)._fingerprint


@pytest.mark.parametrize(
    ("overrides", "ram", "reason"),
    [
        ({}, None, None),
        ({}, 10**9, None),
        ({"pack_sequences": False}, None, "only a packed raw-text bake with an EOS"),
        ({"append_eos": False}, None, "only a packed raw-text bake with an EOS"),
        ({}, 1000, "of available host RAM"),
    ],
)
def test_only_a_packed_text_bake_of_a_parquet_file_that_fits_in_ram_reads_it_into_memory(
    tmp_path, monkeypatch, caplog, overrides, ram, reason
):
    monkeypatch.setattr(prepare_dataset_tool, "available_host_ram_bytes", lambda: ram)
    args = PrepareDatasetArguments(input=_parquet(tmp_path), output=str(tmp_path / "out"))
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        in_memory = prepare_dataset_tool.is_in_memory_input(args, _config("model", **overrides))

    reasons = [record.message for record in caplog.records if "through datasets" in record.message]
    assert in_memory == (reason is None)
    assert len(reasons) == (reason is not None) and all(reason in message for message in reasons), reasons


def test_an_input_that_is_no_local_parquet_file_reads_through_datasets_without_a_reason(tmp_path, caplog):
    args = PrepareDatasetArguments(input=str(tmp_path / "saved"), output=str(tmp_path / "out"))
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        assert not prepare_dataset_tool.is_in_memory_input(args, _config("model"))
    assert not caplog.records


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
