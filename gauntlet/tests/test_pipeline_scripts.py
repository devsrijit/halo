"""The data scripts of the recipes: the paths that became arguments, on tiny made-up rows."""

import hashlib
import json

import pytest

from gauntlet.benchmark_tools import BENCHMARK_NAME_KEYS
from gauntlet.pipeline import (
    assemble_mix7,
    check_no_openai_text,
    gen_anchor_chains,
    gen_mix6,
    gen_mix6_chains,
    make_mix4b_prefixes,
)
from gauntlet.tests.pipeline_rows import mix4b_inputs, mix7_base_inputs, write_jsonl


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(module, monkeypatch, *arguments):
    monkeypatch.setattr("sys.argv", [module.__name__, *map(str, arguments)])
    module.main()


def test_mix4b_prefixes_drop_the_dependent_scenarios_and_every_system_message(tmp_path, monkeypatch):
    paths = mix4b_inputs(tmp_path)
    out = tmp_path / "out" / "prefixes.jsonl"
    out.parent.mkdir()
    run(make_mix4b_prefixes, monkeypatch, "--scenarios", paths["scenarios"], "--prefixes", paths["prefixes"],
        "--plain-prefixes", paths["plain"], "--out", out)  # fmt: skip
    rows = read_rows(out)
    # The prefixes of scenarios 1 and 2 that had a system message are gone; the ones without it stay.
    assert sorted(row["id"] for row in rows) == [
        "anchor-s1-0001-missing",
        "anchor-s1-0002-missing",
        "anchor-s1-0003-missing",
        "anchor-s1-0003-t1d0",
        "plain-s1-0001-q0",
        "plain-s1-0002-q0",
    ]
    assert all(message["role"] != "system" for row in rows for message in row["messages"])
    kept = next(row for row in rows if row["id"] == "anchor-s1-0003-t1d0")
    assert kept["source"] == "anchor-mix4b" and kept["anchor"] == {
        **kept["anchor"],
        "system": False,
        "had_system_in_mix4": True,
    }
    manifest = json.loads((out.parent / "prefixes.manifest.json").read_text())
    assert manifest["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert manifest["dependent_scenarios"] == {
        "anchor-s1-0001": "a scripted call holds a value that only the system message stated",
        "anchor-s1-0002": "a user turn refers to the instructions",
    }
    assert (manifest["prefixes"], manifest["dropped: depends on the system message"]) == (6, 2)


def test_mix4b_prefixes_need_each_input_path(monkeypatch):
    with pytest.raises(SystemExit):
        run(make_mix4b_prefixes, monkeypatch, "--scenarios", "s", "--prefixes", "p", "--out", "o")


def test_the_mix7_base_keeps_reviewed_lines_and_drops_the_coded_classes(tmp_path, monkeypatch):
    paths = mix7_base_inputs(tmp_path)
    out = tmp_path / "base.jsonl"
    run(assemble_mix7, monkeypatch, "base", "--build", paths["build"], "--prefixes", paths["prefixes"],
        "--mix5-reviewed", paths["mix5"], "--mix6-reviewed", paths["mix6"], "--out", out)  # fmt: skip
    assert [row["id"] for row in read_rows(out)] == [
        "gauntlet-0", "gauntlet-2", "keep-clean", "keep-planted", "chain-1", "plain-1",
    ]  # fmt: skip
    # The reviewed lines pass as bytes.
    mix5_lines = paths["mix5"].read_bytes().splitlines(keepends=True)
    assert out.read_bytes().startswith(mix5_lines[0] + mix5_lines[1])
    assert (tmp_path / "base.coded-drop-ids.txt").read_text().split() == [
        "class-a",
        "class-b",
        "class-d",
        "class-j",
        "class-n2",
    ]
    manifest = json.loads((tmp_path / "base.manifest.json").read_text())
    assert manifest["coded_drops_by_class"] == {"A": 1, "B": 1, "D": 1, "J": 1, "N2": 1}
    assert manifest["mix5_reviewed_sha256"] == hashlib.sha256(paths["mix5"].read_bytes()).hexdigest()
    assert manifest["mix6_reviewed_sha256"] == hashlib.sha256(paths["mix6"].read_bytes()).hexdigest()
    assert manifest["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


def test_the_mix7_base_stops_when_a_reviewed_gauntlet_line_is_not_rebuilt(tmp_path, monkeypatch):
    paths = mix7_base_inputs(tmp_path)
    rows = read_rows(paths["mix5"])
    rows[0]["messages"][-1]["content"] = "Changed."
    write_jsonl(paths["mix5"], rows)
    with pytest.raises(SystemExit, match="1 reviewed gauntlet lines"):
        run(assemble_mix7, monkeypatch, "base", "--build", paths["build"], "--prefixes", paths["prefixes"],
            "--mix5-reviewed", paths["mix5"], "--mix6-reviewed", paths["mix6"], "--out", tmp_path / "base.jsonl")  # fmt: skip


def test_the_mix7_base_needs_the_two_reviewed_sets(monkeypatch):
    with pytest.raises(SystemExit):
        run(assemble_mix7, monkeypatch, "base", "--build", "b", "--prefixes", "p", "--out", "o")


def test_mix7_prefixes_take_the_system_message_of_their_id(tmp_path, monkeypatch):
    prefixes = [{"id": f"p{n}", "messages": [{"role": "user", "content": f"Request {n}"}]} for n in range(3)]
    systems = [{"id": "p0", "system": "System zero."}, {"id": "p2", "system": "System two."}]
    out = tmp_path / "prefixes.mix5.jsonl"
    run(assemble_mix7, monkeypatch, "prefixes", write_jsonl(tmp_path / "nosystem.jsonl", prefixes),
        write_jsonl(tmp_path / "systems.jsonl", systems), out)  # fmt: skip
    rows = read_rows(out)
    assert [row["id"] for row in rows] == ["p0", "p2"]
    assert rows[1]["messages"] == [
        {"role": "system", "content": "System two."},
        {"role": "user", "content": "Request 2"},
    ]
    assert json.loads((tmp_path / "prefixes.mix5.manifest.json").read_text())["dropped_ids"] == ["p1"]


def test_benchmark_keys_join_the_package_list_with_the_names_of_the_file(tmp_path):
    path = tmp_path / "names.json"
    path.write_text(json.dumps(["ShelfAPI.Set_Shelf-Note", "plain_name"]))
    keys = gen_anchor_chains.benchmark_keys(str(path))
    assert keys == frozenset(BENCHMARK_NAME_KEYS) | {"shelfapisetshelfnote", "setshelfnote", "plainname"}


@pytest.mark.parametrize(
    ("module", "arguments"),
    [
        (gen_anchor_chains, ["scenarios", "out.jsonl"]),
        (gen_anchor_chains, ["plain", "out.jsonl"]),
        (gen_mix6, ["scenarios", "record", "out.jsonl", "--provider", "mistral", "--model", "mistral-large-latest"]),
        (check_no_openai_text, ["set.jsonl", "--systems", "s.jsonl"]),
        (check_no_openai_text, ["set.jsonl", "--scenarios", "s.jsonl"]),
    ],
)
def test_a_command_stops_without_the_file_that_was_a_fixed_path(module, arguments, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run(module, monkeypatch, *arguments)
    assert stop.value.code == 2


def test_the_chain_writer_passes_the_name_file_to_the_generator(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(gen_anchor_chains, "scenarios", seen.append)
    monkeypatch.setattr(gen_anchor_chains, "plain", seen.append)
    run(gen_mix6_chains, monkeypatch, "chains", tmp_path, "--bfcl-names", "names.json", "--count", "3")
    run(gen_mix6_chains, monkeypatch, "plain", tmp_path, "--bfcl-names", "names.json")
    assert [(args.bfcl_names, args.count, args.seed, args.model) for args in seen] == [
        ("names.json", 3, 6, "mistral-large-latest"),
        ("names.json", 150, 6, "mistral-large-latest"),
    ]
    assert gen_anchor_chains.DOMAINS == gen_mix6.DOMAINS == gen_anchor_chains.PLAIN_DOMAINS


def test_the_openai_check_reads_the_source_files_of_its_arguments(tmp_path, monkeypatch, capsys):
    systems = write_jsonl(
        tmp_path / "systems.jsonl", [{"id": "p0", "system": "You are a placeholder shelf assistant."}]
    )
    target = {"role": "assistant", "content": "Done."}
    rows = [
        {"id": "hit", "source": "s", "kind": "general_clean", "tools": "[]",
         "messages": [{"role": "system", "content": "You are a placeholder  shelf assistant."}, target]},
        {"id": "miss", "source": "s", "kind": "general_clean", "tools": "[]",
         "messages": [{"role": "system", "content": "You are another placeholder assistant."}, target]},
    ]  # fmt: skip
    arguments = [write_jsonl(tmp_path / "set.jsonl", rows), "--systems", systems, "--scenarios"]
    run(check_no_openai_text, monkeypatch, *arguments)
    report = json.loads(capsys.readouterr().out)
    assert (report["rows"], report["rows_with_exact_match"], report["example_ids"]) == (2, 1, ["hit"])
    with pytest.raises(SystemExit) as stop:
        run(check_no_openai_text, monkeypatch, *arguments, "--expect-clean")
    assert stop.value.code == 1
