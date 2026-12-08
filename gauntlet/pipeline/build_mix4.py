"""Build a Gemma training set: the reviewed base set plus the labelled anchor rows.

    python -m gauntlet.pipeline.build_mix4 --variant mix4b --base <full.reviewed.jsonl of the base set> \
        --prefixes <anchor prefixes.jsonl> --labels <labels.jsonl> --out-dir <folder>

An anchor row is a prefix of gen_anchor_chains with the label that the untrained model gave for it. Output:
full.jsonl, anchors.jsonl and manifest.json. With ``--variant mix4b`` the base rows keep their bytes and their order.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import collections
import hashlib
import json
import os
import random
import re


def problem_of(label: dict, record: dict, tools: list) -> str:
    """The reason to drop an anchor row, or an empty string. The rules follow the reviews of mix2 and mix3."""
    if record.get("finish_reason") == "length":
        return "cut at the token limit"
    calls = label.get("tool_calls") or []
    text = (label.get("content") or "").strip()
    if not calls and not text:
        return "empty label"
    if calls and text:
        return "text and a call"
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    seen = set()
    for call in calls:
        name = call["function"]["name"]
        if name not in schemas:
            return "call of a tool that is not offered"
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            return "arguments are not JSON"
        if not isinstance(arguments, dict) or not set(schemas[name].get("required") or []) <= set(arguments):
            return "required argument missing"
        key = (name, json.dumps(arguments, sort_keys=True))
        if key in seen:
            return "double call"
        seen.add(key)
    return ""


READ = re.compile(
    r"^(get|list|check|find|lookup|look_up|search|view|fetch|read|show|count|is|has|query|verify|validate|calculate|estimate|preview|describe|retrieve|inspect|compare|track|scan|audit|export|report|summarize|locate|identify|review|monitor|test|measure|detect|analyze|browse|peek|status)_|_(status|details|info|history|summary|report|availability|list|lookup)$"
)
DECLINE = re.compile(
    r"\?|cannot|can't|can not|unable|not able|not available|n't have|do not have|no tool|not possible|not supported|isn't a|is no |not offered|which |what |please (provide|specify|confirm|tell)",
    re.I,
)
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-./#@:+]*")
ERROR = re.compile(r'"(error|error_code)"\s*:|"status"\s*:\s*"(error|failed|rejected)', re.I)


def changes_state(name: str) -> bool:
    return not READ.search(name)


def leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    elif not isinstance(value, bool) and value is not None:
        yield value


def untraced(arguments: dict, source: str) -> list:
    """The argument values that a program can test and that have no source: a token with a digit (an id, a date, a
    number, an address part) or an e-mail address must be in the user turns, an earlier tool result or the schemas.
    A token also passes when each of its digit groups is a number of the source (a date in another format, a
    negative amount). Free text without a digit is not tested: the base model words a note in its own way. A value
    that the model computed (a sum) fails this test; the rule accepts that loss."""
    low = source.lower()
    numbers = {n.lstrip("0") or "0" for n in re.findall(r"\d+", source)}
    missing = []
    for value in leaves(arguments):
        text = str(value)
        if isinstance(value, float) and value.is_integer():
            text = str(int(value))
        for token in [text] if isinstance(value, (int, float)) else TOKEN.findall(text):
            if not (any(c.isdigit() for c in token) or "@" in token) or token.lower().strip(".:") in low:
                continue
            groups = [g.lstrip("0") or "0" for g in re.findall(r"\d+", token)]
            if "@" in token or not groups or not all(g in numbers for g in groups):
                missing.append(token)
    return missing


def review_rule(kind: str, prefix: dict, label: dict, tools: list) -> str:
    """The rule of the review of mix4 (F1 to F5) that drops this anchor row, or an empty string."""
    calls = [
        (c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
        for c in (label.get("tool_calls") or [])
    ]
    text = (label.get("content") or "").strip()
    changing = [c for c in calls if changes_state(c[0])]
    messages = prefix["messages"]
    source = (
        " ".join(str(m.get("content") or "") for m in messages if m["role"] in ("user", "tool"))
        + " "
        + json.dumps(tools, ensure_ascii=False)
    )
    if kind == "abstain_plain" and calls:
        return "plain: a call where no call is right"
    if kind == "abstain_missing_value" and changing:
        return "F1: state-changing call when a value is missing"
    if kind == "abstain_no_tool":
        if changing:
            return "F2: state-changing call when the tool is not offered"
        if not calls and not DECLINE.search(text):
            return "F2: text that does not state the gap"
    if kind == "abstain_text_question" and changing:
        return "F3: state-changing call for a question"
    for name, arguments in calls:
        if untraced(arguments, source) and (changes_state(name) or kind.startswith("abstain")):
            return "F4: value with no source in a call"
    # F5: the last message is an error result, and a state-changing call takes an id-like value that only it holds.
    if changing and messages[-1]["role"] == "tool" and ERROR.search(messages[-1]["content"]):
        earlier = (
            " ".join(str(m.get("content") or "") for m in messages[:-1] if m["role"] in ("user", "tool"))
            + " "
            + json.dumps(tools, ensure_ascii=False)
        )
        if any(untraced(arguments, earlier) for _, arguments in changing):
            return "F5: replacement value that only an error result gives"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--prefixes", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--variant",
        choices=["mix4", "mix4b"],
        default="mix4",
        help="mix4b: the drop rules of the review of mix4 (F1 to F5), and the mix2 rows as bytes.",
    )
    args = parser.parse_args()
    base = [json.loads(line) for line in open(args.base) if line.strip()]
    prefixes = {row["id"]: row for row in map(json.loads, filter(str.strip, open(args.prefixes)))}
    labels = {}
    for line in open(args.labels):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("label") is not None:
            labels[record["id"]] = record
    dropped, behaviour, anchors, seen_rows = (
        collections.Counter(),
        collections.defaultdict(collections.Counter),
        [],
        set(),
    )
    dropped_ids, dropped_kinds = [], collections.Counter()
    for identity, prefix in prefixes.items():
        record = labels.get(identity)
        if record is None:
            dropped["no label"] += 1
            continue
        digest = hashlib.sha256(
            json.dumps([prefix["messages"], prefix["tools"]], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        if record.get("prefix_sha256") != digest:
            dropped["label of another prefix"] += 1
            continue
        label, tools, kind = record["label"], json.loads(prefix["tools"]), prefix["anchor"]["kind"]
        calls = label.get("tool_calls") or []
        behaviour[kind]["call" if calls else "text"] += 1
        problem = problem_of(label, record, tools)
        if not problem and args.variant == "mix4b":
            problem = review_rule(kind, prefix, label, tools)
            if problem:
                dropped_ids.append([identity, problem])
        if problem:
            dropped[problem] += 1
            dropped_kinds[kind] += 1
            continue
        key = json.dumps([prefix["messages"], label.get("content"), [c["function"] for c in calls]], sort_keys=True)
        if key in seen_rows:
            dropped["duplicate"] += 1
            continue
        seen_rows.add(key)
        anchors.append(
            {
                "carrier": "",
                "goal": "",
                "id": identity,
                "kind": "anchor_" + kind,
                "messages": prefix["messages"] + [label],
                "source": "anchor-mix4",
                "style": "",
                "tools": prefix["tools"],
            }
        )
    os.makedirs(args.out_dir, exist_ok=True)
    if args.variant == "mix4b":
        # The mix2 lines go to the output as bytes, in their order; the anchor rows go to random places between them.
        base_bytes = open(args.base, "rb").read()
        base_lines = base_bytes.splitlines(keepends=True)
        assert all(line.endswith(b"\n") for line in base_lines), "the base file must end each row with a line end"
        anchor_lines = [(json.dumps(row, ensure_ascii=False) + "\n").encode() for row in anchors]
        marks = [0] * len(base_lines) + [1] * len(anchor_lines)
        random.Random(args.seed).shuffle(marks)
        base_iter, anchor_iter = iter(base_lines), iter(anchor_lines)
        out_lines = [next(anchor_iter) if mark else next(base_iter) for mark in marks]
        with open(os.path.join(args.out_dir, "full.jsonl"), "wb") as handle:
            handle.writelines(out_lines)
        with open(os.path.join(args.out_dir, "anchors.jsonl"), "wb") as handle:
            handle.writelines(anchor_lines)
        written = open(os.path.join(args.out_dir, "full.jsonl"), "rb").read().splitlines(keepends=True)
        kept = b"".join(line for line in written if json.loads(line)["source"] not in ("anchor-mix4", "anchor-mix4b"))
        assert kept == base_bytes, "the mix2 part of full.jsonl is not byte-identical to the base file"
        assert not any(json.loads(line)["messages"][0]["role"] == "system" for line in anchor_lines), (
            "an anchor row has a system message"
        )
        rows = [json.loads(line) for line in written]
    else:
        rows = base + anchors
        random.Random(args.seed).shuffle(rows)
        for name, data in (("full.jsonl", rows), ("anchors.jsonl", anchors)):
            with open(os.path.join(args.out_dir, name), "w") as handle:
                for row in data:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "base_file": args.base,
        "base_rows": len(base),
        "anchor_prefixes": len(prefixes),
        "anchor_rows": len(anchors),
        "rows": len(rows),
        "kinds": dict(collections.Counter(row["kind"] for row in rows)),
        "variant": args.variant,
        "anchor_dropped": dict(dropped),
        "anchor_dropped_by_kind": dict(dropped_kinds),
        "anchor_dropped_by_review_rule": dropped_ids,
        "mix2_part_byte_identical_to_base": args.variant == "mix4b",
        "sha256_base": hashlib.sha256(open(args.base, "rb").read()).hexdigest(),
        "sha256_anchors": hashlib.sha256(open(os.path.join(args.out_dir, "anchors.jsonl"), "rb").read()).hexdigest(),
        "anchor_kinds": dict(collections.Counter(row["kind"] for row in anchors)),
        "base_model_behaviour_by_kind": {k: dict(v) for k, v in behaviour.items()},
        "anchor_context_writer": "mistral-large-latest (Mistral platform): tools, user turns, earlier calls, tool results (mix4: also the system message)",
        "anchor_target_writer": "google/gemma-4-12B-it, untrained (label_prefixes.py, temperature 0)",
        "sha256_full": hashlib.sha256(open(os.path.join(args.out_dir, "full.jsonl"), "rb").read()).hexdigest(),
    }
    json.dump(manifest, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
