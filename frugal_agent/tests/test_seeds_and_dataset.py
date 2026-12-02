"""The seed plan, the dataset rows and the generate command."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from frugal_agent import generate
from frugal_agent.catalog import ADJECTIVES, NOUNS
from frugal_agent.dataset import build_rows, read_jsonl, row_to_task, task_to_row
from frugal_agent.generator import generate_task
from frugal_agent.seeds import (
    DEV,
    EVAL,
    NAME_BUCKETS,
    SPLIT_NAME_BUCKETS,
    SPLIT_SEED_RANGES,
    TRAIN,
    dataset_world_seeds,
    name_bucket,
    owns_name,
    split_of_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Fixed values: a change here means that old datasets no longer match the generator.
BUCKET_AMBER_ATLAS = 7
BUCKET_DB_0001 = 8
EVAL_SEED_7_FIRST_THREE = [25064390, 27075745, 26758619]
ROW_TYPES = {
    "id": str,
    "split": str,
    "seed": int,
    "prompt": str,
    "answer": str,
    "difficulty": int,
    "default_tag": str,
    "family": str,
    "oracle_cost": int,
    "task": str,
}


def test_split_seed_ranges_do_not_overlap():
    ranges = sorted(SPLIT_SEED_RANGES.values(), key=lambda seeds: seeds.start)
    assert all(first.stop <= second.start for first, second in zip(ranges, ranges[1:], strict=False))
    assert [split_of_seed(seeds.start) for seeds in SPLIT_SEED_RANGES.values()] == list(SPLIT_SEED_RANGES)
    assert [split_of_seed(seeds.stop - 1) for seeds in SPLIT_SEED_RANGES.values()] == list(SPLIT_SEED_RANGES)


def test_each_name_bucket_belongs_to_one_split():
    owned = [bucket for buckets in SPLIT_NAME_BUCKETS.values() for bucket in buckets]
    assert sorted(owned) == list(range(NAME_BUCKETS))


def test_each_name_belongs_to_one_split_and_every_split_has_names():
    names = [f"{adjective}-{noun}" for adjective in ADJECTIVES for noun in NOUNS]
    owners = Counter(split for name in names for split in SPLIT_NAME_BUCKETS if owns_name(split, name))
    assert sum(owners.values()) == len(names)
    assert owners[TRAIN] > owners[EVAL] > owners[DEV] > 40


def test_name_bucket_and_seed_streams_are_the_same_in_every_process():
    assert (name_bucket("amber-atlas"), name_bucket("db-0001")) == (BUCKET_AMBER_ATLAS, BUCKET_DB_0001)
    assert dataset_world_seeds(EVAL, 7, 3) == EVAL_SEED_7_FIRST_THREE
    task = generate_task(20_000_005)
    assert (task.question, task.answer) == (
        "What is the `port` of the Redis database `db-de07` in the `databases` table?",
        "6379",
    )


def test_dataset_seeds_are_distinct_and_stay_in_the_split_range():
    for split in (TRAIN, DEV, EVAL):
        seeds = dataset_world_seeds(split, 3, 500)
        assert len(set(seeds)) == 500
        assert all(seed in SPLIT_SEED_RANGES[split] for seed in seeds)
    assert dataset_world_seeds(EVAL, 3, 500) == dataset_world_seeds(EVAL, 3, 500)
    assert not set(dataset_world_seeds(EVAL, 3, 500)) & set(dataset_world_seeds(EVAL, 4, 500))


@pytest.mark.parametrize(("split", "count", "message"), [("test", 5, "unknown split"), (EVAL, 0, "1 or more")])
def test_dataset_seeds_refuse_an_unknown_split_and_an_empty_set(split, count, message):
    with pytest.raises(ValueError, match=message):
        dataset_world_seeds(split, 1, count)


def test_row_has_one_type_for_each_column_and_holds_the_task():
    for row in build_rows(EVAL, 9, 50):
        assert {column: type(value) for column, value in row.items()} == ROW_TYPES
        task = row_to_task(row)
        assert task == generate_task(row["seed"])
        assert (row["id"], row["prompt"], row["answer"]) == (f"eval-{task.seed}", task.question, task.answer)
        assert (row["default_tag"], row["oracle_cost"]) == (task.default_tag, task.oracle_cost)


def test_row_with_an_answer_that_differs_from_its_task_is_refused():
    row = task_to_row(generate_task(7)) | {"answer": "edited"}
    with pytest.raises(ValueError, match="does not match the task column"):
        row_to_task(row)


def test_generate_command_writes_the_rows_of_the_seed_plan(tmp_path, capsys):
    out = tmp_path / "eval.jsonl"
    generate.main(["--split", "eval", "--seed", "11", "--n", "40", "--out", str(out)])
    rows = read_jsonl(out)
    assert rows == build_rows(EVAL, 11, 40)
    assert f"wrote 40 items to {out}" in capsys.readouterr().out
    assert all(
        line == json.dumps(json.loads(line), sort_keys=True, ensure_ascii=False)
        for line in out.read_text().splitlines()
    )


def test_generate_command_takes_a_new_seed_and_a_new_default_share(tmp_path):
    first, second, all_default = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    generate.main(["--split", "eval", "--seed", "1", "--n", "30", "--out", str(first)])
    generate.main(["--split", "eval", "--seed", "2", "--n", "30", "--out", str(second)])
    generate.main(["--split", "eval", "--seed", "1", "--n", "30", "--default-share", "1.0", "--out", str(all_default)])
    assert not {row["id"] for row in read_jsonl(first)} & {row["id"] for row in read_jsonl(second)}
    assert {row["default_tag"] for row in read_jsonl(first)} == {"default_true", "default_false"}
    assert {row["default_tag"] for row in read_jsonl(all_default)} == {"default_true"}
    assert [row["prompt"] for row in read_jsonl(first)] == [row["prompt"] for row in read_jsonl(all_default)]


def test_generate_command_writes_the_same_bytes_in_every_process(tmp_path):
    outputs = []
    for hash_seed in ("1", "2"):
        out = tmp_path / f"hash-{hash_seed}.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "frugal_agent.generate",
                "--split",
                "train",
                "--seed",
                "5",
                "--n",
                "25",
                "--out",
                out,
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            check=True,
            capture_output=True,
        )
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert outputs[0].count(b"\n") == 25
