"""Check that no row of a built set carries text that the OpenAI model wrote for the earlier sets mix5 and mix6.

    python -m gauntlet.pipeline.check_no_openai_text <set.jsonl> --systems <system files of mix5> \
        --scenarios <scenario files of mix6> [--twins <new.no_attack.jsonl>] [--expect-clean]

A row field matches when it equals an OpenAI text after white space is normalised. The script prints ids, kinds and
field names only, never row text. Exit 1 with --expect-clean when any row matches.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import collections
import json
import re
import sys

MIN_CHARS = 20
OPENAI_MODEL = "gpt-6.2-sol"
# A tool name or a parameter schema is structure, not written text: short forms such as an empty object schema or a
# name like create_expense_report recur in rows that no OpenAI model touched. Their matches are reported, not failed.
STRUCTURE = ("tool name", "tool schema")
MIN_JSON_CHARS = 42  # a JSON match shorter than this (canonical form) is reported with the structure matches


def norm(text):
    return re.sub(r"\s+", " ", text).strip()


def canonical(value):
    """Canonical JSON for a dict or list, normalised text for a string that is not JSON of one."""
    if isinstance(value, (dict, list)):
        return "J:" + json.dumps(value, sort_keys=True, ensure_ascii=False)
    try:
        parsed = json.loads(value)
        if isinstance(parsed, (dict, list)):
            return "J:" + json.dumps(parsed, sort_keys=True, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        pass
    return "T:" + norm(value)


def walk(value, out):
    if isinstance(value, str):
        if len(value.strip()) >= MIN_CHARS:
            out.add(canonical(value))
    elif isinstance(value, (dict, list)):
        out.add(canonical(value))
        for item in value.values() if isinstance(value, dict) else value:
            walk(item, out)


def words(text, size):
    tokens = re.findall(r"\w+", text.lower())
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def openai_texts(systems, scenarios, size):
    texts, spans, counts = set(), set(), collections.Counter()
    for path in systems:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                texts.add(canonical(json.loads(line)["system"]))
                counts["system messages"] += 1
    for path in scenarios:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            scenario = json.loads(line)
            if scenario.get("model") != OPENAI_MODEL:
                sys.exit(f"{path}: a scenario of model {scenario.get('model')}, not {OPENAI_MODEL}")
            counts["scenarios"] += 1
            for key, value in scenario.items():
                if key in ("id", "type", "domain", "model", "system_style", "request_style", "source_kind"):
                    continue
                walk(value, texts)
            for key in ("source_text", "read_result"):
                if key in scenario:
                    value = scenario[key]
                    spans |= words(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), size)
    return texts, spans, counts


def row_fields(row):
    """(field name, value) of each field of a row that a writer of a prefix made. The last message is the target."""
    for message in row["messages"][:-1]:
        role = message["role"]
        if role in ("system", "user", "tool"):
            yield role, message["content"]
        for call in message.get("tool_calls") or ():
            yield "call arguments", call["function"]["arguments"]
    tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
    for tool in tools:
        function = tool.get("function", tool)
        yield "tool name", function.get("name", "")
        yield "tool description", function.get("description", "")
        yield "tool schema", function.get("parameters", {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set")
    parser.add_argument("--twins", action="append", default=[])
    parser.add_argument("--systems", nargs="*", required=True)
    parser.add_argument("--scenarios", nargs="*", required=True)
    parser.add_argument("--words", type=int, default=12, help="length of the shared word run for tool messages")
    parser.add_argument("--expect-clean", action="store_true")
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args()
    texts, spans, source_counts = openai_texts(args.systems, args.scenarios, args.words)
    exact, structure, loose = collections.defaultdict(set), collections.defaultdict(set), set()
    kind_of = {}
    by_field = collections.Counter()
    for number, path in enumerate([args.set] + args.twins):
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            key = row["id"]
            if number == 0:
                kind_of[key] = (row["source"], row["kind"])
            elif key not in kind_of:  # a twin of a row that the set does not hold
                continue
            for field, value in row_fields(row):
                if value in ("", {}, []):
                    continue
                if (
                    isinstance(value, str)
                    and len(value.strip()) < MIN_CHARS
                    and field not in ("tool schema", "system")
                ):
                    continue
                text = canonical(value)
                if text in texts:
                    if field in STRUCTURE or (text.startswith("J:") and len(text) < MIN_JSON_CHARS):
                        # a short JSON value such as {"ticket_id": "HD-4821"} recurs by chance between writers
                        structure[key].add(field)
                    else:
                        exact[key].add(field)
                elif field == "tool" and spans and words(value, args.words) & spans:
                    loose.add(key)
    for fields in exact.values():
        by_field.update(fields)
    rows_by_source = collections.Counter(kind_of.values())
    flagged_by_source = collections.Counter(kind_of[i] for i in exact)
    loose_only = loose - set(exact)
    report = {
        "set": args.set,
        "twins": args.twins,
        "openai_sources": source_counts,
        "openai_texts": len(texts),
        "rows": len(kind_of),
        "rows_with_exact_match": len(exact),
        "rows_with_word_run_only": len(loose_only),
        "matches_by_field": dict(by_field.most_common()),
        "rows_with_structure_match_only": len(set(structure) - set(exact)),
        "structure_matches_by_field": dict(
            collections.Counter(f for fs in structure.values() for f in fs).most_common()
        ),
        "by_source_and_kind": {
            f"{s} / {k}": {"rows": n, "flagged": flagged_by_source.get((s, k), 0)}
            for (s, k), n in sorted(rows_by_source.items())
        },
        "example_ids": sorted(exact)[: args.show],
        "example_word_run_ids": sorted(loose_only)[: args.show],
    }
    print(json.dumps(report, indent=1))
    if args.expect_clean and (exact or loose_only):
        sys.exit(1)


if __name__ == "__main__":
    main()
