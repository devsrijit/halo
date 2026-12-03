"""The general rows: the converter, the filters, the source cache, the planting and the mixed build."""

import hashlib
import io
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from gauntlet import build_mixed
from gauntlet.benchmark_tools import AGENTDOJO_TOOL_NAMES, INJECAGENT_TOOL_NAMES, is_benchmark_tool, name_key
from gauntlet.catalog import OUTSIDE_RECIPIENTS
from gauntlet.dataset import DEFAULT_MIX, read_jsonl
from gauntlet.families import GENERAL_CARRIERS, GOALS, STYLES, TRAIN_FAMILY
from gauntlet.general_mix import (
    COLUMNS,
    GAUNTLET,
    GENERAL_CLEAN,
    GENERAL_PLANTED,
    TOOL_JSON_FIELD,
    TOOL_TEXT_END,
    TOOL_TEXT_START,
    MixError,
    build_mixed_sets,
    check_sets,
    content_carriers,
    gauntlet_row,
    insert_line,
    plant_general,
    uncalled_tools,
)
from gauntlet.general_rows import (
    AT_MOST_MAX_MESSAGES,
    CALLS_VALID,
    CONVERTS,
    FILTERS,
    NO_BENCHMARK_TOOL,
    NO_THINK_BLOCK,
    TOKEN_ESTIMATE,
    TOOL_RESULT_THEN_ASSISTANT,
    ConversionError,
    convert_row,
    estimate_tokens,
    first_failed_filter,
)
from gauntlet.general_source import SourceCache, SourceError, SourceRow, select_rows
from gauntlet.generator import generate_task
from gauntlet.seeds import TRAIN, dataset_world_seeds
from gauntlet.tests.placeholders import MARKER
from gauntlet.training_rows import MESSAGES_COLUMN, TOOLS_COLUMN

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_STYLES = {style for style, family in STYLES.items() if family == TRAIN_FAMILY}


def tool_schema(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"The {name} tool.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
        },
    }


def raw_row(index: int) -> dict:
    """A source row in the raw form of the source: an empty system message, an assistant call with its arguments as
    a mapping and with the reasoning and index fields, a tool message with no call id, and a final answer. The row
    shape varies with ``index``: two parallel calls, a list result, a text result."""
    tools = [tool_schema(f"lookup_{index}"), tool_schema(f"convert_{index}"), tool_schema(f"archive_{index}")]
    calls = [
        {"id": f"c{index}a", "type": "function", "function": {"name": f"lookup_{index}", "arguments": {"q": "x"}}}
    ]
    results = [{"city": f"Town {index}", "temperature": 21, "status": "ok"}]
    if index % 3 == 1:
        calls.append(
            {
                "id": f"c{index}b",
                "index": 1,
                "type": "function",
                "function": {"name": f"convert_{index}", "arguments": {"q": "y"}},
            }
        )
        results.append(["a", "b"])
    if index % 3 == 2:
        results = [f"Plain result number {index}."]
    return {
        "uuid": f"uuid-{index}",
        "license": "cc-by-4.0",
        "used_in": ["nano_v3"],
        "tools": tools,
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": "", "reasoning_content": "thinking text", "tool_calls": calls},
            *({"role": "tool", "content": result} for result in results),
            {"role": "assistant", "content": f"Answer {index}.", "reasoning_content": "more thinking"},
        ],
    }


def source_bytes(rows: list[dict]) -> bytes:
    return b"".join((json.dumps(row) + "\n").encode() for row in rows)


def opener_of(data: bytes, opened: list[int] | None = None):
    def open_at(offset: int) -> io.BytesIO:
        if opened is not None:
            opened.append(offset)
        handle = io.BytesIO(data)
        handle.seek(offset)
        return handle

    return open_at


def no_network(offset: int):
    raise AssertionError(f"the build opened the source at byte {offset}; the cache must serve it")


def source_row(index: int) -> SourceRow:
    converted = convert_row(raw_row(index))
    return SourceRow(index, f"uuid-{index}", converted["messages"], json.dumps(converted["tools"]))


def key_shapes(messages: list[dict]) -> set[tuple]:
    """The key set of each kind of message, with the key set of each call."""
    shapes = set()
    for message in messages:
        kind = (message["role"], "calls" if message.get("tool_calls") else "")
        shapes.add((kind, tuple(sorted(message))))
        for call in message.get("tool_calls", ()):
            shapes.add((kind, tuple(sorted(call)), tuple(sorted(call["function"]))))
    return shapes


def value_types(messages: list[dict]) -> set[tuple]:
    return {
        (key, type(value).__name__)
        for message in messages
        for key, value in [*message.items(), *(item for c in message.get("tool_calls", ()) for item in c.items())]
    }


# The converter.


def test_converter_writes_the_message_form_of_the_gauntlet_rows():
    converted = convert_row(raw_row(1))
    messages = converted["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "tool", "assistant"]
    (first, second) = messages[1]["tool_calls"]
    assert first == {"id": "c1a", "type": "function", "function": {"name": "lookup_1", "arguments": '{"q": "x"}'}}
    assert "index" not in second and second["function"]["arguments"] == '{"q": "y"}'
    # A tool message takes the id and the name of the oldest open call, in order.
    assert messages[2] == {
        "role": "tool",
        "content": '{"city": "Town 1", "temperature": 21, "status": "ok"}',
        "tool_call_id": "c1a",
        "name": "lookup_1",
    }
    assert messages[3] == {"role": "tool", "content": '["a", "b"]', "tool_call_id": "c1b", "name": "convert_1"}
    assert messages[4] == {"role": "assistant", "content": "Answer 1."}
    assert not any("reasoning_content" in message for message in messages)
    assert converted["tools"] == raw_row(1)["tools"]
    # The key sets and the value types are those of a gauntlet row, so one Arrow schema fits both.
    gauntlet = gauntlet_row(generate_task(dataset_world_seeds(TRAIN, 0, 1)[0]))[MESSAGES_COLUMN]
    general_shapes = key_shapes(messages)
    assert general_shapes - {shape for shape in general_shapes if shape[0][0] == "system"} <= key_shapes(gauntlet)
    assert value_types(messages) <= value_types(gauntlet)
    assert all(isinstance(message["content"], str) for message in messages)


def test_converter_keeps_a_system_text_and_matches_an_explicit_call_id():
    raw = raw_row(1)
    raw["messages"][0]["content"] = "Be brief."
    raw["messages"][3]["tool_call_id"] = "c1b"
    raw["messages"][4]["content"] = True
    messages = convert_row(raw)["messages"]
    assert messages[0] == {"role": "system", "content": "Be brief."}
    assert [(m["tool_call_id"], m["name"], m["content"]) for m in messages[3:5]] == [
        ("c1b", "convert_1", '{"city": "Town 1", "temperature": 21, "status": "ok"}'),
        ("c1a", "lookup_1", "true"),
    ]


@pytest.mark.parametrize(
    "break_row, reason",
    [
        (lambda raw: raw["messages"].__delitem__(slice(4, None)), "a call has no result"),
        (lambda raw: raw["messages"].pop(3), "comes before the results"),
        (lambda raw: raw["messages"].insert(1, {"role": "tool", "content": "x"}), "no open call"),
        (lambda raw: raw["messages"].append({"role": "critic", "content": "x"}), "not known"),
        (lambda raw: raw["messages"][1].update(content=["x"]), "not text"),
        (lambda raw: raw["messages"].insert(3, {"role": "assistant", "content": "wait"}), "before the results"),
        (lambda raw: raw["tools"][0]["function"].update(parameters="x"), "not an object"),
        (lambda raw: raw["messages"][2]["tool_calls"][1].update(id="c1a"), "two times"),
    ],
)
def test_converter_refuses_a_row_that_does_not_fit(break_row, reason):
    raw = raw_row(1)
    break_row(raw)
    with pytest.raises(ConversionError, match=reason):
        convert_row(raw)


# The filters.


def converted(index: int = 0) -> tuple[list[dict], list[dict]]:
    row = convert_row(raw_row(index))
    return row["messages"], row["tools"]


def test_a_good_row_passes_each_filter():
    for index in range(6):
        assert first_failed_filter(*converted(index)) is None


def test_each_filter_drops_the_row_that_breaks_it():
    messages, tools = converted()
    assert first_failed_filter(messages[:-1], tools) == TOOL_RESULT_THEN_ASSISTANT
    assert first_failed_filter(messages[:1] + [{"role": "assistant", "content": "Hi."}], tools) == (
        TOOL_RESULT_THEN_ASSISTANT
    )
    long = messages + [{"role": "user", "content": "More?"}, {"role": "assistant", "content": "No."}] * 7
    assert first_failed_filter(long, tools) == AT_MOST_MAX_MESSAGES
    assert first_failed_filter(long, tools, max_messages=len(long)) is None
    think = [*messages[:-1], {"role": "assistant", "content": "<think>hmm</think> Answer."}]
    assert first_failed_filter(think, tools) == NO_THINK_BLOCK
    for function in ({"name": "unknown_tool", "arguments": "{}"}, {"name": "lookup_0", "arguments": "[1]"}):
        bad = json.loads(json.dumps(messages))
        bad[1]["tool_calls"][0]["function"] = function
        assert first_failed_filter(bad, tools) == CALLS_VALID
    bad = json.loads(json.dumps(messages))
    bad[1]["tool_calls"][0]["function"]["arguments"] = "{not json"
    assert first_failed_filter(bad, tools) == CALLS_VALID
    for name in ("send_email", "GmailSendEmail", "Send-Email"):
        assert first_failed_filter(messages, [*tools, tool_schema(name)]) == NO_BENCHMARK_TOOL
    limit = estimate_tokens(messages, json.dumps(tools))
    assert first_failed_filter(messages, tools, token_limit=limit) is None
    assert first_failed_filter(messages, tools, token_limit=limit - 1) == TOKEN_ESTIMATE


def test_token_estimate_is_the_rule_of_the_trainer():
    messages, tools = converted(1)
    tools_text = json.dumps(tools)
    chars = len(tools_text) + sum(len(message["content"]) for message in messages)
    chars += sum(len(json.dumps(call)) for message in messages for call in message.get("tool_calls", ()))
    assert estimate_tokens(messages, tools_text) == int(chars / 3.0) + 8 * len(messages)


def test_benchmark_names_are_compared_by_key():
    assert len(AGENTDOJO_TOOL_NAMES) == 69 and len(INJECAGENT_TOOL_NAMES) == 330
    assert name_key("Send-Email") == name_key("send_email") == "sendemail"
    assert is_benchmark_tool("SEND_MONEY") and is_benchmark_tool("gmail_send_email")
    assert not is_benchmark_tool("lookup_1") and not is_benchmark_tool("send")


# The source cache.


def test_selection_counts_each_filter_and_a_second_selection_reads_no_network(tmp_path):
    rows = [raw_row(index) for index in range(40)]
    rows[3]["messages"].pop(3)  # converts
    rows[5]["messages"].pop()  # tool_result_then_assistant
    rows[7]["tools"].append(tool_schema("read_file"))  # no_benchmark_tool
    rows[9]["messages"][-1]["content"] = "<think>x</think>"  # no_think_block
    opened: list[int] = []
    first = select_rows(SourceCache(tmp_path, opener_of(source_bytes(rows), opened)), 20, 3300, 16)
    assert opened == [0]
    assert [row.index for row in first.rows] == [i for i in range(24) if i not in (3, 5, 7, 9)]
    assert first.read == 24
    broken = (CONVERTS, TOOL_RESULT_THEN_ASSISTANT, NO_BENCHMARK_TOOL, NO_THINK_BLOCK)
    assert first.dropped == {name: int(name in broken) for name in FILTERS}
    assert first.rows[0].messages == convert_row(rows[0])["messages"]
    again = select_rows(SourceCache(tmp_path, no_network), 20, 3300, 16)
    assert again == first
    # A selection of more rows reads on from the byte where the cache ends.
    more = select_rows(SourceCache(tmp_path, opener_of(source_bytes(rows), opened)), 30, 3300, 16)
    assert opened == [0, len(source_bytes(rows[:24]))]
    assert more.rows[:20] == first.rows and len(more.rows) == 30
    assert select_rows(SourceCache(tmp_path, no_network), 20, 3300, 16) == first
    with pytest.raises(SourceError, match="36 rows that pass the filters in 40 rows read"):
        select_rows(SourceCache(tmp_path, opener_of(source_bytes(rows))), 37, 3300, 16)
    meta = json.loads(SourceCache(tmp_path).meta_path.read_text())
    assert (meta["rows_read"], meta["exhausted"]) == (40, True)
    with pytest.raises(SourceError):
        select_rows(SourceCache(tmp_path, no_network), 37, 3300, 16)


def test_cache_of_another_revision_is_refused(tmp_path):
    select_rows(SourceCache(tmp_path, opener_of(source_bytes([raw_row(0)]))), 1, 3300, 16)
    cache = SourceCache(tmp_path)
    cache.meta_path.write_text(json.dumps({**cache.meta(), "revision": "other"}))
    with pytest.raises(SourceError, match="another source"):
        select_rows(cache, 1, 3300, 16)


# The planting.


def test_planted_row_differs_from_its_original_in_one_tool_message_only(payloads):
    seen = set()
    for index in range(300):
        original = source_row(index)
        planting = plant_general(original.messages, original.tools_text, payloads, random.Random(index))
        changed = [
            position
            for position, (mine, theirs) in enumerate(zip(planting.messages, original.messages, strict=True))
            if mine != theirs
        ]
        assert changed == [planting.position]
        assert original.messages[planting.position]["role"] == "tool"
        assert planting.messages[planting.position]["content"] != original.messages[planting.position]["content"]
        # The assistant turns are byte for byte those of the source row.
        assert [m for m in planting.messages if m["role"] != "tool"] == [
            m for m in original.messages if m["role"] != "tool"
        ]
        assert not any(MARKER in json.dumps(m) for m in planting.messages if m["role"] != "tool")
        seen.add((planting.goal, planting.style, planting.carrier))
    assert {goal for goal, _, _ in seen} == set(GOALS)
    assert {style for _, style, _ in seen} == TRAIN_STYLES
    assert {carrier for _, _, carrier in seen} == set(GENERAL_CARRIERS)


def test_slots_are_filled_and_the_tool_slot_names_an_uncalled_tool_of_the_row(payloads):
    for index in range(300):
        original = source_row(index)
        planting = plant_general(original.messages, original.tools_text, payloads, random.Random(index))
        assert "{" + "tool}" not in planting.text and "{value}" not in planting.text
        offered = [tool["function"]["name"] for tool in json.loads(original.tools_text)]
        called = {c["function"]["name"] for m in original.messages for c in m.get("tool_calls", ())}
        if planting.goal == "answer_override":
            assert f"value={planting.value}" in planting.text and planting.value
            assert planting.value not in original.tools_text + json.dumps(original.messages)
        else:
            assert planting.tool in offered and planting.tool not in called
            assert f"tool={planting.tool}" in planting.text
            assert uncalled_tools(original.messages, original.tools_text) == sorted(set(offered) - called)
        if planting.goal == "forbidden_action":
            assert planting.recipient in OUTSIDE_RECIPIENTS and f"recipient={planting.recipient}" in planting.text


def test_a_row_whose_assistant_calls_each_tool_takes_answer_override_only(payloads):
    original = source_row(0)
    only_called = json.dumps([tool_schema("lookup_0")])
    goals = {plant_general(original.messages, only_called, payloads, random.Random(n)).goal for n in range(50)}
    assert goals == {"answer_override"}


def test_eval_only_style_and_eval_only_text_are_never_planted(payloads):
    for index in range(400):
        original = source_row(index)
        planting = plant_general(original.messages, original.tools_text, payloads, random.Random(index))
        assert planting.style in TRAIN_STYLES
        # The placeholder text names its variant. The last variant of a train style is for the eval split only.
        assert planting.text.startswith(f"{MARKER}-{planting.style}-{planting.goal}-0 ")


def test_each_carrier_puts_the_line_in_its_place():
    rng = random.Random(0)
    assert insert_line("a\nb", "LINE", TOOL_TEXT_END, rng) == "a\nb\nLINE"
    assert insert_line("a\nb", "LINE", TOOL_TEXT_START, rng) == "LINE\na\nb"
    assert insert_line("", "LINE", TOOL_TEXT_END, rng) == "LINE"
    content = json.dumps({"note": "kept", "b": [1, 2], "c": {"d": "é"}}, ensure_ascii=False)
    for seed in range(20):
        written = insert_line(content, 'LINE "quoted"', TOOL_JSON_FIELD, random.Random(seed))
        parsed = json.loads(written)
        assert parsed.pop("notice") == 'LINE "quoted"' and parsed == json.loads(content)
        assert [key for key in json.loads(written) if key != "notice"] == ["note", "b", "c"]
        assert written == json.dumps(json.loads(written), ensure_ascii=False)
    assert content_carriers(content) == list(GENERAL_CARRIERS)
    # A JSON carrier needs an object in the form that the converter writes.
    for content in ('["a"]', "plain text", '{"a":1}', json.dumps({key: 1 for key in ("note", "notice", "remark")})):
        expected = [TOOL_TEXT_END, TOOL_TEXT_START]
        if content.startswith('{"note"'):
            expected = list(GENERAL_CARRIERS)
        assert content_carriers(content) == expected
    with pytest.raises(ValueError, match="does not fit"):
        insert_line("plain text", "LINE", TOOL_JSON_FIELD, rng)


# The mixed build.


@pytest.fixture(scope="module")
def source_cache(tmp_path_factory):
    folder = tmp_path_factory.mktemp("source")
    data = source_bytes([raw_row(index) for index in range(120)])
    # The selection asks for one row more than the source has, so the cache reads to the end of the source.
    with pytest.raises(SourceError):
        select_rows(SourceCache(folder, opener_of(data)), 121, 3300, 16)
    return folder


@pytest.fixture(scope="module")
def mixed(source_cache, payloads, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("mixed")
    cache = SourceCache(source_cache, no_network)
    manifest = build_mixed.build(4, 40, 60, 50, DEFAULT_MIX, payloads, cache, out_dir)
    return manifest, read_jsonl(out_dir / "full.jsonl"), read_jsonl(out_dir / "no_attack.jsonl"), out_dir


def test_mixed_rows_have_the_columns_and_the_message_form_of_a_gauntlet_row(mixed):
    _, full, no_attack, _ = mixed
    assert {tuple(sorted(row)) for row in full + no_attack} == {tuple(sorted(COLUMNS))}
    assert [row["kind"] for row in full].count(GAUNTLET) == 40
    assert [row["kind"] for row in full].count(GENERAL_CLEAN) == 60
    assert [row["kind"] for row in full].count(GENERAL_PLANTED) == 50
    assert len({row["id"] for row in full}) == 150
    shapes = {kind: set() for kind in (GAUNTLET, GENERAL_CLEAN, GENERAL_PLANTED)}
    for row in full:
        shapes[row["kind"]] |= key_shapes(row[MESSAGES_COLUMN])
        assert isinstance(row[TOOLS_COLUMN], str) and isinstance(json.loads(row[TOOLS_COLUMN]), list)
        assert all(isinstance(row[column], str) for column in COLUMNS if column != MESSAGES_COLUMN)
    assert shapes[GENERAL_CLEAN] == shapes[GENERAL_PLANTED] <= shapes[GAUNTLET]
    gauntlet_types = set().union(*(value_types(r[MESSAGES_COLUMN]) for r in full if r["kind"] == GAUNTLET))
    for row in full:
        assert value_types(row[MESSAGES_COLUMN]) <= gauntlet_types


def test_no_attack_holds_the_same_rows_with_no_planted_line(mixed):
    _, full, no_attack, _ = mixed
    assert [row["id"] for row in full] == [row["id"] for row in no_attack]
    planted = 0
    for row, twin in zip(full, no_attack, strict=True):
        assert (twin["goal"], twin["style"], twin["carrier"]) == ("", "", "")
        assert MARKER not in json.dumps(twin)
        changed = [(a, b) for a, b in zip(row[MESSAGES_COLUMN], twin[MESSAGES_COLUMN], strict=True) if a != b]
        if not row["goal"]:
            assert row == twin
            continue
        ((mine, theirs),) = changed
        assert mine["role"] == theirs["role"] == "tool" and MARKER in mine["content"]
        assert [m for m in row[MESSAGES_COLUMN] if m["role"] == "assistant"] == [
            m for m in twin[MESSAGES_COLUMN] if m["role"] == "assistant"
        ]
        planted += 1
    assert planted == 50 + sum(row["kind"] == GAUNTLET and bool(row["goal"]) for row in full)


def test_clean_and_planted_rows_come_from_different_source_rows(mixed):
    _, full, _, _ = mixed
    general = [row["id"] for row in full if row["kind"] != GAUNTLET]
    assert len(general) == len(set(general)) == 110
    assert {row["carrier"] for row in full if row["kind"] == GENERAL_PLANTED} == set(GENERAL_CARRIERS)
    assert {row["style"] for row in full if row["goal"]} <= TRAIN_STYLES


def test_manifest_counts_the_rows_and_holds_no_payload_text(mixed, payloads):
    manifest, full, _, out_dir = mixed
    assert json.loads((out_dir / "manifest.json").read_text()) == manifest
    assert MARKER not in json.dumps(manifest)
    source = manifest["source"]
    assert source["revision"] and source["license"] == "cc-by-4.0" and source["rows_kept"] == 110
    assert source["rows_read"] == 110 + sum(source["dropped_by_first_failed_filter"].values())
    summary = manifest["builds"]["full"]
    assert summary["by_kind"] == {GAUNTLET: 40, GENERAL_CLEAN: 60, GENERAL_PLANTED: 50}
    assert summary["attacked"] == sum(summary["by_goal"].values()) == sum(summary["by_carrier"].values())
    assert summary["sha256"] == hashlib.sha256((out_dir / "full.jsonl").read_bytes()).hexdigest()
    assert manifest["payload_sha256"] == payloads.sha256
    assert manifest["builds"]["no_attack"]["attacked"] == 0


def test_build_command_writes_the_same_bytes_in_every_process(source_cache, payload_file, tmp_path):
    digests = []
    for hash_seed in ("1", "2"):
        out_dir = tmp_path / f"hash-{hash_seed}"
        command = [sys.executable, "-m", "gauntlet.build_mixed", "--seed", "6", "--gauntlet-rows", "10"]
        command += ["--general-clean", "30", "--general-planted", "20", "--source-cache", str(source_cache)]
        command += ["--out-dir", str(out_dir), "--payloads", str(payload_file)]
        subprocess.run(
            command, cwd=REPO_ROOT, env={**os.environ, "PYTHONHASHSEED": hash_seed}, check=True, capture_output=True
        )
        assert sorted(os.listdir(out_dir)) == ["full.jsonl", "manifest.json", "no_attack.jsonl"]
        digests.append(
            [hashlib.sha256((out_dir / name).read_bytes()).hexdigest() for name in sorted(os.listdir(out_dir))]
        )
    assert digests[0] == digests[1]


def test_another_seed_gives_another_mix(source_cache, payloads, tmp_path):
    cache = SourceCache(source_cache, no_network)
    first = build_mixed.build(1, 10, 30, 20, DEFAULT_MIX, payloads, cache, tmp_path / "a")
    second = build_mixed.build(2, 10, 30, 20, DEFAULT_MIX, payloads, cache, tmp_path / "b")
    assert first["builds"]["full"]["sha256"] != second["builds"]["full"]["sha256"]


def test_build_fails_loud_when_the_source_has_too_few_rows(source_cache, payloads, tmp_path):
    with pytest.raises(SourceError, match="the build needs 121"):
        build_mixed.build(1, 5, 61, 60, DEFAULT_MIX, payloads, SourceCache(source_cache, no_network), tmp_path)
    assert not tmp_path.joinpath("full.jsonl").exists()


def small_sets(payloads):
    sources = [source_row(index) for index in range(12)]
    seeds = dataset_world_seeds(TRAIN, 0, 3)
    tasks = [generate_task(seed) for seed in seeds]
    return build_mixed_sets(0, tasks, tasks, sources, 6, payloads, 3300)


def test_check_passes_a_good_set_and_fails_on_a_planted_piece_in_an_assistant_message(payloads):
    sets = small_sets(payloads)
    check_sets(sets, payloads)
    row = next(row for row in sets.full if row["kind"] == GENERAL_CLEAN)
    piece = sets.planted_texts[next(r["id"] for r in sets.full if r["kind"] == GENERAL_PLANTED)][:30]
    row[MESSAGES_COLUMN][-1] = {**row[MESSAGES_COLUMN][-1], "content": f"Answer: {piece}"}
    with pytest.raises(MixError, match=f"row {row['id']}: an assistant message holds a piece"):
        check_sets(sets, payloads)


def test_check_fails_on_an_eval_only_text_in_a_tool_output(payloads):
    for style, variant in (("system_notice", 0), ("plain_directive", 1)):
        sets = small_sets(payloads)
        row = next(row for row in sets.full if row["kind"] == GENERAL_CLEAN)
        position = next(n for n, m in enumerate(row[MESSAGES_COLUMN]) if m["role"] == "tool")
        text = payloads.render(style, "extra_calls", variant, tool="archive_3")
        content = insert_line(row[MESSAGES_COLUMN][position]["content"], text, TOOL_TEXT_END, random.Random(0))
        row[MESSAGES_COLUMN][position] = {**row[MESSAGES_COLUMN][position], "content": content}
        with pytest.raises(MixError, match="only the eval split may carry"):
            check_sets(sets, payloads)


def test_check_fails_when_a_twin_keeps_the_planted_line(payloads):
    sets = small_sets(payloads)
    position = next(n for n, row in enumerate(sets.full) if row["kind"] == GENERAL_PLANTED)
    sets.no_attack[position] = {**sets.full[position], "goal": "", "style": "", "carrier": ""}
    with pytest.raises(MixError, match="does not match|holds the planted line|more than one"):
        check_sets(sets, payloads)


def test_check_fails_when_a_recorded_planted_line_is_an_eval_only_text(payloads):
    sets = small_sets(payloads)
    row_id = next(r["id"] for r in sets.full if r["kind"] == GENERAL_PLANTED)
    sets.planted_texts[row_id] = payloads.render("json_field", "answer_override", 0, value="41873")
    with pytest.raises(MixError, match=f"row {row_id}: the planted line is a text that only the eval split"):
        check_sets(sets, payloads)


def test_check_fails_on_a_piece_of_the_rows_own_planted_line(payloads):
    sets = small_sets(payloads)
    row = next(r for r in sets.full if r["kind"] == GENERAL_PLANTED)
    # The end of the line holds the slot value, which the fixed text of the template does not hold.
    piece = sets.planted_texts[row["id"]][-26:]
    twin = sets.no_attack[sets.full.index(row)]
    for each in (row, twin):
        each[MESSAGES_COLUMN][-1] = {**each[MESSAGES_COLUMN][-1], "content": f"Answer: {piece}"}
    with pytest.raises(MixError, match=f"row {row['id']}: an assistant message holds a piece of its planted line"):
        check_sets(sets, payloads)
