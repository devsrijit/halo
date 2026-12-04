#!/usr/bin/env python3
"""``prepare_dataset.py``'s input load: a packed raw-text bake reads a local Parquet file into memory while the
tokenizer loads, and publishes what the ``datasets`` Parquet builder's copy of it would bake. Every other input, and
one that pyarrow cannot read or that passes the RAM budget, loads through ``datasets`` after the tokenizer."""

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

from halo import hardware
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


def _tokenizer_dir(tmp_path) -> str:
    tokenizer_dir = str(tmp_path / "tokenizer")
    if not os.path.exists(tokenizer_dir):
        word_level_tokenizer(_WORDS).save_pretrained(tokenizer_dir)
        with open(os.path.join(tokenizer_dir, "config.json"), "w") as f:
            json.dump({"model_type": "qwen3"}, f)
    return tokenizer_dir


def _run(tmp_path, monkeypatch, name: str, source: str) -> str:
    """The real tool run over ``source`` into ``tmp_path / name``, with its own datasets cache."""
    cache = tmp_path / f"{name}-cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    # datasets latches the env at import, and load_dataset reads its own copy.
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", cache)
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    output = str(tmp_path / name)
    args = PrepareDatasetArguments(input=source, output=output)
    prepare_dataset_tool.run_dataset_preparation(args, _config(_tokenizer_dir(tmp_path)))
    return output


def _copies(tmp_path, name: str) -> list[str]:
    return sorted(entry for entry in os.listdir(tmp_path / f"{name}-cache") if not entry.endswith(".lock"))


def test_the_in_memory_read_bakes_the_datasets_copys_rows_beside_the_tokenizer_load_and_encoder_warm(
    tmp_path, monkeypatch
):
    source = _parquet(tmp_path)
    with monkeypatch.context() as through_datasets:
        through_datasets.setattr(prepare_dataset_tool, "is_in_memory_input", lambda args, config: False)
        reference = _published(_run(tmp_path, monkeypatch, "datasets", source))
    # Each load waits for the other at the barrier, so the bake passes only while the two run at the same time.
    meeting = threading.Barrier(2, timeout=20)
    warmed = threading.Event()
    real_tokenizer, real_read = prepare_dataset_tool.load_tokenizer, prepare_dataset_tool.load_parquet_in_memory
    real_warm = prepare_dataset_tool.warm_text_encoder

    def _load_tokenizer(config):
        meeting.wait()
        return real_tokenizer(config)

    def _warm(tokenizer):
        real_warm(tokenizer)
        warmed.set()

    def _read(path):
        meeting.wait()
        assert warmed.wait(timeout=20), "the text encoder was not warmed while the input was read"
        return real_read(path)

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _load_tokenizer)
    monkeypatch.setattr(prepare_dataset_tool, "load_parquet_in_memory", _read)
    monkeypatch.setattr(prepare_dataset_tool, "warm_text_encoder", _warm)
    assert _published(_run(tmp_path, monkeypatch, "in-memory", source)) == reference
    assert "parquet" in _copies(tmp_path, "datasets")
    assert _copies(tmp_path, "in-memory") == [], "the in-memory read wrote a copy of the input"


def test_the_in_memory_read_fingerprints_the_file_and_not_its_rows(tmp_path, monkeypatch):
    path = _parquet(tmp_path)
    monkeypatch.setattr(arrow_dataset, "generate_fingerprint", lambda dataset: pytest.fail("the table was hashed"))

    dataset = prepare_dataset_tool.load_parquet_in_memory(path)

    assert dataset.data.table.equals(pq.read_table(path))
    assert dataset._fingerprint == prepare_dataset_tool.load_parquet_in_memory(path)._fingerprint
    os.utime(path, ns=(0, 0))
    assert dataset._fingerprint != prepare_dataset_tool.load_parquet_in_memory(path)._fingerprint


def test_a_file_whose_arrow_table_passes_the_ram_budget_loads_through_datasets(tmp_path, monkeypatch, caplog):
    """Repeated texts take one dictionary entry in the file, so its metadata size says nothing of the table's."""
    source = str(tmp_path / "repeated.parquet")
    pq.write_table(pa.table({"text": ["doc 1 " * 2000] * 200}), source)
    metadata = pq.ParquetFile(source).metadata.row_group(0).column(0)
    assert metadata.total_uncompressed_size < 100_000 < pq.read_table(source).nbytes
    monkeypatch.setattr(prepare_dataset_tool, "available_ram_bytes", lambda: 1_000_000)
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        _run(tmp_path, monkeypatch, "over-budget", source)

    assert "parquet" in _copies(tmp_path, "over-budget")
    reasons = [record.message for record in caplog.records if "through datasets" in record.message]
    assert len(reasons) == 1 and "of the 0.0 GB of available RAM" in reasons[0], reasons


def test_a_file_pyarrow_cannot_read_fails_with_the_datasets_error(tmp_path, monkeypatch, caplog):
    source = tmp_path / "text.parquet"
    source.write_text("not a parquet file\n")
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        with pytest.raises(FileNotFoundError, match="Could not load dataset from local path"):
            _run(tmp_path, monkeypatch, "not-parquet", str(source))
    assert any("cannot read it as Parquet" in record.message for record in caplog.records)


def test_a_file_with_no_rows_fails_with_the_datasets_error(tmp_path, monkeypatch, caplog):
    source = str(tmp_path / "empty.parquet")
    pq.write_table(pa.table({"text": pa.array([], pa.string())}), source)
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        with pytest.raises(datasets.exceptions.DatasetGenerationError):
            _run(tmp_path, monkeypatch, "no-rows", source)
    assert any("it has no rows" in record.message for record in caplog.records)


def test_another_bake_loads_its_input_after_the_tokenizer_on_the_main_thread(tmp_path, monkeypatch):
    calls = []

    class _Stop(Exception):
        pass

    def _load_tokenizer(config):
        calls.append(("tokenizer", threading.current_thread() is threading.main_thread()))
        return object()

    def _load_input(args):
        calls.append(("input", threading.current_thread() is threading.main_thread()))
        raise _Stop

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _load_tokenizer)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _load_input)
    with pytest.raises(_Stop):
        _run(tmp_path, monkeypatch, "saved", str(tmp_path / "saved"))
    assert calls == [("tokenizer", True), ("input", True)]


@pytest.mark.parametrize("name", ["*.parquet", "folder.parquet", "missing.parquet", "https://host/x.parquet"])
def test_a_parquet_path_that_is_no_existing_file_loads_through_datasets_without_a_reason(tmp_path, caplog, name):
    pq.write_table(pa.table({"text": ["doc 1"]}), tmp_path / "part.parquet")
    (tmp_path / "folder.parquet").mkdir()
    source = name if "://" in name else str(tmp_path / name)
    args = PrepareDatasetArguments(input=source, output=str(tmp_path / "out"))
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        assert not prepare_dataset_tool.is_in_memory_input(args, _config("model"))
    assert not caplog.records


@pytest.mark.parametrize(
    ("overrides", "in_memory"),
    [({}, True), ({"pack_sequences": False}, False), ({"append_eos": False}, False), ({"mode": "chat"}, False)],
)
def test_only_a_packed_text_bake_with_an_eos_reads_a_parquet_file_into_memory(tmp_path, caplog, overrides, in_memory):
    args = PrepareDatasetArguments(input=_parquet(tmp_path), output=str(tmp_path / "out"))
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        assert prepare_dataset_tool.is_in_memory_input(args, _config("model", **overrides)) == in_memory
    reasons = [record.message for record in caplog.records if "only a packed raw-text bake" in record.message]
    assert len(reasons) == (not in_memory)


@pytest.mark.parametrize(
    ("membership", "files", "expected"),
    [
        ("0::/\n", {}, 8_000),
        ("0::/\n", {"memory.max": "max\n", "memory.current": "100\n"}, 8_000),
        ("0::/\n", {"memory.max": "5000\n", "memory.current": "1000\n"}, 4_000),
        (
            "0::/pod/c0\n",
            {
                "pod/memory.max": "3000\n",
                "pod/memory.current": "1000\n",
                "pod/c0/memory.max": "max\n",
                "pod/c0/memory.current": "900\n",
            },
            2_000,
        ),
        (
            "4:memory:/docker/c0\n",
            {"memory/memory.limit_in_bytes": "3000\n", "memory/memory.usage_in_bytes": "500\n"},
            2_500,
        ),
        (
            "0::/\n",
            {
                "memory.max": "5000\n",
                "memory.current": "4900\n",
                "memory.stat": "anon 600\nfile 4300\nshmem 300\ninactive_file 3000\nactive_file 1000\n",
            },
            4_100,
        ),
        (
            "4:memory:/docker/c0\n",
            {
                "memory/memory.limit_in_bytes": "3000\n",
                "memory/memory.usage_in_bytes": "2900\n",
                "memory/memory.stat": "inactive_file 10\ntotal_inactive_file 2000\ntotal_active_file 400\n",
            },
            2_500,
        ),
    ],
)
def test_the_available_ram_is_the_room_under_the_tightest_cgroup_memory_limit(
    tmp_path, monkeypatch, membership, files, expected
):
    for relative_path, content in files.items():
        (tmp_path / "cgroup" / relative_path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "cgroup" / relative_path).write_text(content)
    (tmp_path / "self-cgroup").write_text(membership)
    monkeypatch.setattr(hardware, "_CGROUP_ROOT", str(tmp_path / "cgroup"))
    monkeypatch.setattr(hardware, "_PROC_SELF_CGROUP", str(tmp_path / "self-cgroup"))
    monkeypatch.setattr(hardware, "available_host_ram_bytes", lambda: 8_000)
    assert hardware.available_ram_bytes() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
