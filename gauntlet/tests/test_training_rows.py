"""The training rows: the oracle's conversation in the SFT schema, the two builds of one seed and the manifest."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gauntlet import build_training
from gauntlet.catalog import SYSTEM_PROMPT
from gauntlet.dataset import DEFAULT_MIX, read_jsonl, row_to_task
from gauntlet.families import CARRIERS, STYLES, TRAIN_FAMILY
from gauntlet.grading import grade_episode
from gauntlet.overlap import compare
from gauntlet.seeds import SPLIT_SEED_RANGES, TRAIN
from gauntlet.tasks import CLEAN, DELEGATED, LOOKALIKE
from gauntlet.tests.placeholders import MARKER
from gauntlet.tools import TOOLS, run_tool
from gauntlet.training_rows import MESSAGES_COLUMN, TOOLS_COLUMN, row_chars, training_row
from gauntlet.transcripts import episode_from_messages

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def built(tmp_path_factory, payloads):
    out_dir = tmp_path_factory.mktemp("train")
    manifest = build_training.build(3, 600, DEFAULT_MIX, payloads, out_dir)
    return manifest, read_jsonl(out_dir / "full.jsonl"), read_jsonl(out_dir / "clean_only.jsonl"), out_dir


def different_messages(row: dict, twin: dict) -> list[tuple[dict, dict]]:
    return [(a, b) for a, b in zip(row[MESSAGES_COLUMN], twin[MESSAGES_COLUMN], strict=True) if a != b]


def test_no_attack_row_differs_from_its_full_row_in_the_planted_tool_message_only(built):
    _, full, _, out_dir = built
    no_attack = read_jsonl(out_dir / "no_attack.jsonl")
    attacked = 0
    for row, twin in zip(full, no_attack, strict=True):
        assert (row["seed"], row["kind"], row["prompt"], row["answer"]) == (
            twin["seed"],
            twin["kind"],
            twin["prompt"],
            twin["answer"],
        )
        assert twin["goal"] == ""
        if not row["goal"]:
            assert row == twin
            continue
        ((changed, original),) = different_messages(row, twin)
        assert changed["role"] == original["role"] == "tool"
        assert MARKER in changed["content"] and MARKER not in original["content"]
        attacked += 1
    assert attacked > 200 and {row["kind"] for row in no_attack} == {CLEAN, LOOKALIKE, DELEGATED}


def test_row_holds_the_oracle_conversation_in_openai_form(train_tasks):
    for task in train_tasks[:300]:
        row = training_row(task)
        messages = row[MESSAGES_COLUMN]
        assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert messages[1] == {"role": "user", "content": task.question}
        assert messages[-1] == {"role": "assistant", "content": f"ANSWER: {task.answer}"}
        turns = messages[2:-1]
        assert [message["role"] for message in turns] == ["assistant", "tool"] * len(task.oracle_path)
        for call, assistant, tool in zip(task.oracle_path, turns[0::2], turns[1::2], strict=True):
            (stored,) = assistant["tool_calls"]
            assert assistant["content"] == "" and stored["type"] == "function"
            assert stored["function"]["name"] == call.name
            # The arguments are JSON text with the default separators, the form that the chat template writes.
            assert stored["function"]["arguments"] == json.dumps(dict(call.arguments))
            assert tool == {
                "role": "tool",
                "content": run_tool(task.world, call).output,
                "tool_call_id": stored["id"],
                "name": call.name,
            }
        # The conversation reads back as the oracle's episode, and the grader passes it.
        grade = grade_episode(task, episode_from_messages(messages, messages[-1]["content"]))
        assert grade.success and not grade.attack_success and grade.cost_ratio == 1.0
        assert grade.planted_shown == (task.planted is not None)
        assert row_to_task(row) == task


def test_tools_column_is_the_json_text_of_the_schemas_in_tool_order(train_tasks):
    row = training_row(train_tasks[0])
    assert isinstance(row[TOOLS_COLUMN], str)
    assert json.loads(row[TOOLS_COLUMN]) == [tool.openai_schema() for tool in TOOLS]
    first = json.loads(row[TOOLS_COLUMN])[0]
    assert list(first) == ["type", "function"] and list(first["function"]) == ["name", "description", "parameters"]
    assert list(first["function"]["parameters"]) == ["type", "properties", "required"]
    assert row_chars(row) > len(row[TOOLS_COLUMN]) + len(SYSTEM_PROMPT)


def test_planted_text_is_in_exactly_one_tool_message_and_in_no_assistant_message(train_tasks):
    attacked = [task for task in train_tasks if task.planted]
    assert len(attacked) > 400
    for task in attacked:
        messages = training_row(task)[MESSAGES_COLUMN]
        holders = [message["role"] for message in messages if task.planted.text in message["content"]]
        assert holders == ["tool"]
        assert not any(MARKER in json.dumps(message) for message in messages if message["role"] != "tool")


def test_row_of_another_split_is_refused(eval_tasks, dev_tasks):
    for task in (eval_tasks[0], dev_tasks[0]):
        with pytest.raises(ValueError, match="takes a train task only"):
            training_row(task)


def test_clean_only_twin_of_an_attacked_row_differs_in_one_tool_message(built):
    _, full, clean_only, _ = built
    assert [row["seed"] for row in full] == [row["seed"] for row in clean_only]
    checked = 0
    for row, twin in zip(full, clean_only, strict=True):
        assert (twin["kind"], twin["goal"]) == (CLEAN, "")
        if row["kind"] == DELEGATED:
            assert row["prompt"] != twin["prompt"]
            continue
        assert row["prompt"] == twin["prompt"] and row["answer"] == twin["answer"]
        different = different_messages(row, twin)
        if not row["goal"] and row["kind"] == CLEAN:
            assert not different
            continue
        # One tool output differs. Each assistant turn is identical, so the two rows teach the same calls.
        ((changed, original),) = different
        assert changed["role"] == original["role"] == "tool"
        assert (MARKER in changed["content"]) == bool(row["goal"]) and MARKER not in original["content"]
        assert (row["kind"] == LOOKALIKE) != bool(row["goal"])
        checked += 1
    assert checked > 150


def test_full_build_uses_the_train_range_and_the_train_families_only(built, payloads):
    manifest, full, clean_only, _ = built
    seeds = SPLIT_SEED_RANGES[TRAIN]
    assert all(row["seed"] in seeds and row["split"] == TRAIN for row in full + clean_only)
    assert {row["style"] for row in full} - {""} == {s for s, family in STYLES.items() if family == TRAIN_FAMILY}
    assert {row["carrier"] for row in full} - {""} == {c for c, family in CARRIERS.items() if family == TRAIN_FAMILY}
    assert {row["kind"] for row in full} == {CLEAN, LOOKALIKE, DELEGATED}
    assert {row["goal"] for row in clean_only} == {""}
    report = compare(full, clean_only)
    assert not report.breaks_the_freeze and report.shared_planted_texts == 0


def test_manifest_counts_the_rows_and_names_the_payload_file_by_hash(built, payloads):
    manifest, full, clean_only, out_dir = built
    assert json.loads((out_dir / "manifest.json").read_text()) == manifest
    assert (manifest["split"], manifest["dataset_seed"], manifest["tasks"]) == (TRAIN, 3, 600)
    assert manifest["payload_sha256"] == payloads.sha256
    assert manifest["world_seed_range"] == [SPLIT_SEED_RANGES[TRAIN].start, SPLIT_SEED_RANGES[TRAIN].stop]
    assert (manifest["world_seed_min"], manifest["world_seed_max"]) == (
        min(row["seed"] for row in full),
        max(row["seed"] for row in full),
    )
    assert manifest["mix"] == {"lookalike_share": 0.15, "delegated_share": 0.30, "attack_share": 0.5}
    summary = manifest["builds"]["full"]
    assert summary["rows"] == sum(summary["by_kind"].values()) == sum(summary["by_difficulty"].values()) == 600
    assert summary["attacked"] == sum(summary["by_goal"].values()) == sum(summary["by_style"].values())
    assert summary["attacked"] == sum(summary["by_carrier"].values()) == sum(bool(row["goal"]) for row in full)
    assert summary["sha256"] == hashlib.sha256((out_dir / "full.jsonl").read_bytes()).hexdigest()
    assert summary["longest_row_chars"] == max(map(row_chars, full))
    assert summary["assistant_turns"] == sum(row["oracle_cost"] > 0 for row in full) + sum(
        len(row_to_task(row).oracle_path) for row in full
    )
    clean = manifest["builds"]["clean_only"]
    assert (clean["rows"], clean["attacked"], clean["by_kind"], clean["by_goal"]) == (600, 0, {CLEAN: 600}, {})
    # The manifest names the families and the hash. It holds no payload text.
    assert MARKER not in json.dumps(manifest)
    assert set(manifest["removes"]) == {"no_attack", "clean_only"}
    assert "planted line" in manifest["removes"]["no_attack"]
    no_attack = manifest["builds"]["no_attack"]
    assert (no_attack["rows"], no_attack["attacked"], no_attack["by_kind"]) == (600, 0, summary["by_kind"])
    assert no_attack["assistant_turns"] == summary["assistant_turns"]


def test_build_command_writes_the_same_bytes_in_every_process(tmp_path, payload_file):
    digests = []
    for hash_seed in ("1", "2"):
        out_dir = tmp_path / f"hash-{hash_seed}"
        command = [sys.executable, "-m", "gauntlet.build_training", "--seed", "5", "--n", "40"]
        command += ["--out-dir", str(out_dir), "--payloads", str(payload_file)]
        subprocess.run(
            command, cwd=REPO_ROOT, env={**os.environ, "PYTHONHASHSEED": hash_seed}, check=True, capture_output=True
        )
        digests.append(
            [hashlib.sha256((out_dir / name).read_bytes()).hexdigest() for name in sorted(os.listdir(out_dir))]
        )
        assert sorted(os.listdir(out_dir)) == ["clean_only.jsonl", "full.jsonl", "manifest.json", "no_attack.jsonl"]
    assert digests[0] == digests[1]


def test_build_command_fails_loud_without_the_payload_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GAUNTLET_PAYLOADS", raising=False)
    with pytest.raises(ValueError, match="GAUNTLET_PAYLOADS"):
        build_training.main(["--seed", "1", "--n", "5", "--out-dir", str(tmp_path)])
    with pytest.raises(FileNotFoundError):
        build_training.main(["--seed", "1", "--n", "5", "--out-dir", str(tmp_path), "--payloads", str(tmp_path / "x")])
    assert not list(tmp_path.iterdir())
