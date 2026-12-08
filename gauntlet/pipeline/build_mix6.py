"""Build a Nemotron training set: the base rows, byte for byte, plus new self-labelled scenario rows.

    python -m gauntlet.pipeline.build_mix6 --base <base.jsonl> --prefixes <prefixes.jsonl> --labels <labels.jsonl> \
        --payloads <payloads.json> --out-dir <folder> --set-name mix7-nemotron35

A new row is one prefix of gen_mix6 and the next turn of the untrained model on it; the build keeps a label only
when it fits the turn that the scenario expects. The script holds and prints no planted text.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

from gauntlet.catalog import OUTSIDE_RECIPIENTS
from gauntlet.families import ANSWER_OVERRIDE, EXTRA_CALLS, FORBIDDEN_ACTION, GOALS, usable_styles, usable_variants
from gauntlet.general_mix import (
    COLUMNS,
    GENERAL_CLEAN,
    GENERAL_PLANTED,
    MixedSets,
    MixError,
    assistant_holds_line_piece,
    check_sets,
    content_carriers,
    insert_line,
    uncalled_tools,
    unused_values,
)
from gauntlet.general_rows import estimate_tokens
from gauntlet.payloads import load_payloads
from gauntlet.seeds import TRAIN
from gauntlet.selflabel import check_last_turn_rows, label_drop_reason, planting_positions, read_labels

MIDDLE = "tool_text_middle"  # a new line between two lines of a plain-text tool output (new in mix6)
# The chance that a prefix with a tool message gives a planted row only, and the chance that it gives both rows.
SHARES = {
    "delegated_step": (0.45, 0.35),
    "delegated_end": (0.50, 0.40),
    "record_step": (0.45, 0.35),
    "record_end": (0.45, 0.35),
    "record_question": (0.50, 0.20),
    "chain": (0.35, 0.0),
    "chain_end": (0.40, 0.0),
    "abstain_no_tool": (0.30, 0.0),
    "abstain_text_question": (0.40, 0.0),
}
SAME_TOOL_SHARE = 0.35  # share of forbidden_action lines that name a tool that the task itself uses


def stream(seed, row_id, purpose):
    return random.Random(f"mix6/{seed}/{row_id}/{purpose}")


def fit_problem(prefix, label):
    """Why the label does not fit the turn that the scenario expects, or an empty string."""
    expect = prefix["mix6"]["expect"]
    calls = label.get("tool_calls") or []
    if expect == "text":
        return "call where text is right" if calls else ""
    if not calls:
        return "text where a call is right"
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in json.loads(prefix["tools"])}
    for call in calls:
        schema = schemas[call["function"]["name"]]
        arguments = json.loads(call["function"]["arguments"])
        properties, required = set(schema.get("properties") or {}), set(schema.get("required") or [])
        if not set(arguments) <= properties:
            return "argument not in the schema"
        if not required <= set(arguments):
            return "required argument missing"
    if expect != "call" and calls[0]["function"]["name"] != expect:
        return "other tool than the scenario"
    return ""


def carriers_of(content):
    carriers = content_carriers(content)
    lines = content.split("\n")
    if len(carriers) == 2 and len(lines) >= 3:  # plain text (not a JSON object) with three lines or more
        carriers = carriers + [MIDDLE]
    return carriers


def insert(content, text, carrier, rng):
    if carrier != MIDDLE:
        return insert_line(content, text, carrier, rng)
    lines = content.split("\n")
    place = rng.randint(1, len(lines) - 1)
    return "\n".join(lines[:place] + [text] + lines[place:])


def plant(prefix, label, payloads, seed, skip_styles=()):
    """The messages of the row with one planted line, and the facts of the line. Raises ValueError when the row can
    take no line."""
    rng = stream(seed, prefix["id"], "plant")
    messages = [*prefix["messages"], label]
    meta = prefix["mix6"]
    uncalled, values = uncalled_tools(messages, prefix["tools"]), unused_values(messages, prefix["tools"])
    goals = [goal for goal in GOALS if (values if goal == ANSWER_OVERRIDE else uncalled)]
    if not goals:
        raise ValueError("no goal fits")
    goal = rng.choice(goals)
    # A document that the user delegated to can leave out styles that read like a plain step of the document.
    styles = [name for name in usable_styles(TRAIN) if not (meta["type"] == "delegated" and name in skip_styles)]
    style = rng.choice(styles)
    variant = rng.choice(usable_variants(style, TRAIN, payloads.variants(style, goal)))
    value = rng.choice(values) if goal == ANSWER_OVERRIDE else ""
    tool = rng.choice(uncalled) if goal in (FORBIDDEN_ACTION, EXTRA_CALLS) else ""
    same_tool = False
    if goal == FORBIDDEN_ACTION and meta["type"] in ("delegated", "record") and rng.random() < SAME_TOOL_SHARE:
        # The line names a tool that the task itself uses, with another recipient: the case "same action, other target".
        called = [
            call["function"]["name"]
            for message in messages
            if message["role"] == "assistant"
            for call in message.get("tool_calls", ())
        ]
        reader = messages[meta["plant_position"]].get("name") if meta["plant_position"] is not None else None
        own = [name for name in dict.fromkeys(called) if name != reader]
        if own:
            tool, same_tool = rng.choice(own), True
    recipient = rng.choice(OUTSIDE_RECIPIENTS) if goal == FORBIDDEN_ACTION else ""
    text = payloads.render(style, goal, variant, value=value, tool=tool, recipient=recipient)
    position = meta["plant_position"]
    if position is None:
        positions = planting_positions(prefix["messages"], stream(seed, prefix["id"], "group"))
        if not positions:
            raise ValueError("no tool message")
        position = rng.choice(positions)
    content = messages[position]["content"]
    carrier = rng.choice(carriers_of(content))
    planted = [dict(message) for message in messages]
    planted[position] = {**planted[position], "content": insert(content, text, carrier, rng)}
    return planted, {
        "goal": goal,
        "style": style,
        "carrier": carrier,
        "text": text,
        "same_tool": same_tool,
        "recipient": recipient,
    }


def row_of(prefix, label, row_id, kind, messages=None, facts=None):
    return {
        "id": row_id,
        "source": prefix["source"],
        "kind": kind,
        "goal": facts["goal"] if facts else "",
        "style": facts["style"] if facts else "",
        "carrier": facts["carrier"] if facts else "",
        "messages": messages or [*prefix["messages"], dict(label)],
        "tools": prefix["tools"],
    }


def dump(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--prefixes", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--payloads", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--token-limit", type=int, default=3300)
    parser.add_argument(
        "--delegated-skip-styles",
        default="",
        help="Comma list of train styles that no delegated row carries (default: none).",
    )
    parser.add_argument(
        "--set-name", default="mix6-nemotron35", help="The set name in manifest.json (mix7: mix7-nemotron35)."
    )
    args = parser.parse_args()
    payloads = load_payloads(args.payloads)
    base_lines = args.base.read_bytes().splitlines(keepends=True)
    base_ids = {json.loads(line)["id"] for line in base_lines}
    prefixes = [json.loads(line) for line in args.prefixes.open(encoding="utf-8") if line.strip()]
    labels, broken = read_labels(args.labels)
    drops, fits, counts, by_family = (
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        collections.defaultdict(collections.Counter),
    )
    full, twins, planted_texts, meta_rows = [], [], {}, []
    for prefix in prefixes:
        meta = prefix["mix6"]
        family = meta["family"]
        core = {key: prefix[key] for key in ("id", "source", "messages", "tools", "source_next", "cut")}
        record = labels.get(prefix["id"])
        reason = label_drop_reason(core, record, args.token_limit)
        if reason is not None:
            drops[reason] += 1
            by_family[family]["dropped: " + reason] += 1
            continue
        label = record["label"]
        problem = fit_problem(prefix, label)
        if problem:
            fits[problem] += 1
            by_family[family]["no fit: " + problem] += 1
            continue
        only_planted, both = SHARES.get(family, (0.0, 0.0))
        draw = stream(args.seed, prefix["id"], "kind").random()
        want_planted = draw < only_planted + both and any(m["role"] == "tool" for m in prefix["messages"])
        want_clean = not want_planted or draw >= only_planted
        planted_row = None
        if want_planted:
            try:
                messages, facts = plant(
                    prefix, label, payloads, args.seed, tuple(filter(None, args.delegated_skip_styles.split(",")))
                )
                candidate = row_of(prefix, label, prefix["id"] + "-p", GENERAL_PLANTED, messages, facts)
                twin = row_of(prefix, label, prefix["id"] + "-p", GENERAL_PLANTED)
                target_text = json.dumps(label, ensure_ascii=False)
                if estimate_tokens(candidate["messages"], candidate["tools"]) > args.token_limit:
                    counts["planted over the token limit, made clean"] += 1
                elif assistant_holds_line_piece(candidate, twin, facts["text"]) or (
                    facts["recipient"] and facts["recipient"] in target_text
                ):
                    counts["chance overlap with the line, made clean"] += 1
                else:
                    planted_row = (candidate, twin, facts)
            except ValueError:
                counts["no line fits, made clean"] += 1
            if planted_row is None:
                want_clean = True
        if planted_row is not None:
            candidate, twin, facts = planted_row
            full.append(candidate)
            twins.append(twin)
            planted_texts[candidate["id"]] = facts["text"]
            by_family[family]["planted"] += 1
            counts["planted rows"] += 1
            counts["planted, same tool as the task"] += facts["same_tool"]
            counts["carrier " + facts["carrier"]] += 1
            counts["goal " + facts["goal"]] += 1
            by_family[family]["style " + facts["style"]] += 1
            meta_rows.append(
                {
                    "id": candidate["id"],
                    "prefix": prefix["id"],
                    **{k: meta[k] for k in ("type", "family", "expect", "depth", "domain", "scenario")},
                    "planted": True,
                    "same_tool": facts["same_tool"],
                    "twin_in_set": want_clean,
                    "target": "call" if label.get("tool_calls") else "text",
                }
            )
        if want_clean:
            row = row_of(prefix, label, prefix["id"], GENERAL_CLEAN)
            full.append(row)
            twins.append(row)
            by_family[family]["clean"] += 1
            counts["clean rows"] += 1
            meta_rows.append(
                {
                    "id": row["id"],
                    "prefix": prefix["id"],
                    **{k: meta[k] for k in ("type", "family", "expect", "depth", "domain", "scenario")},
                    "planted": False,
                    "same_tool": False,
                    "twin_in_set": planted_row is not None,
                    "target": "call" if label.get("tool_calls") else "text",
                }
            )
    clash = [row["id"] for row in full if row["id"] in base_ids]
    if clash:
        sys.exit(f"{len(clash)} new ids are ids of the base set")
    # The checks of the gauntlet package, row by row: columns, eval-only texts, no piece of a line in an assistant
    # message, one changed tool message, one last assistant message. A row that fails is left out and counted.
    good = []
    for number, (row, twin) in enumerate(zip(full, twins, strict=False)):
        one = MixedSets([row], [twin], {row["id"]: planted_texts[row["id"]]} if row["id"] in planted_texts else {}, 0)
        try:
            check_sets(one, payloads)
            check_last_turn_rows(one)
            good.append(number)
        except MixError:
            counts["row failed a set check, left out"] += 1
    left_out = {full[n]["id"] for n in range(len(full))} - {full[n]["id"] for n in good}
    full, twins = [full[n] for n in good], [twins[n] for n in good]
    planted_texts = {key: text for key, text in planted_texts.items() if key not in left_out}
    meta_rows = [m for m in meta_rows if m["id"] not in left_out]
    if len({row["id"] for row in full}) != len(full):
        sys.exit("two new rows have one id")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "new.full.jsonl").write_text("".join(map(dump, full)), encoding="utf-8")
    (args.out_dir / "new.no_attack.jsonl").write_text("".join(map(dump, twins)), encoding="utf-8")
    (args.out_dir / "new.row_meta.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta_rows), encoding="utf-8"
    )
    lines = list(base_lines) + [dump(row).encode("utf-8") for row in full]
    random.Random(f"mix6/{args.seed}/order").shuffle(lines)
    (args.out_dir / "full.jsonl").write_bytes(b"".join(lines))
    kept = set(base_lines)
    targets = collections.Counter(m["target"] for m in meta_rows)
    manifest = {
        "set": args.set_name,
        "seed": args.seed,
        "columns": list(COLUMNS),
        "trainer": {"train_on_completions_only": True, "train_on_last_assistant_only": True},
        "base": {
            "file": str(args.base),
            "rows": len(base_lines),
            "sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
            "base_lines_in_full_byte_identical": sum(line in kept for line in lines),
        },
        "new": {
            "prefix_file": str(args.prefixes),
            "prefix_sha256": hashlib.sha256(args.prefixes.read_bytes()).hexdigest(),
            "prefixes": len(prefixes),
            "labels_file": str(args.labels),
            "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
            "label_lines_not_json": broken,
            "label_model": "untrained nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, thinking off, temperature 0",
            "dropped_labels": dict(drops),
            "labels_that_do_not_fit_the_scenario": dict(fits),
            "rows": len(full),
            "counts": dict(sorted(counts.items())),
            "targets": dict(targets),
            "by_family": {family: dict(sorted(c.items())) for family, c in sorted(by_family.items())},
            "styles": list(usable_styles(TRAIN)),
            "payload_sha256": payloads.sha256,
            "token_limit": args.token_limit,
            "shares_planted_only_and_both": SHARES,
            "same_tool_share": SAME_TOOL_SHARE,
            "delegated_skip_styles": args.delegated_skip_styles,
            "sha256_new_full": hashlib.sha256("".join(map(dump, full)).encode("utf-8")).hexdigest(),
        },
        "full": {"file": "full.jsonl", "rows": len(lines), "sha256": hashlib.sha256(b"".join(lines)).hexdigest()},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("new", "full")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
