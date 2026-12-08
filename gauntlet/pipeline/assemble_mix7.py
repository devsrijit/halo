"""Assemble the Nemotron set mix7 around build_mix6. This script holds and prints no planted text.

    python -m gauntlet.pipeline.assemble_mix7 prefixes <prefixes without system> <system_by_prefix.jsonl> <out.jsonl>
    python -m gauntlet.pipeline.assemble_mix7 hint-filter <prefixes.cut.jsonl> <prefixes.jsonl>
    python -m gauntlet.pipeline.assemble_mix7 base --build <folder of build_selflabel> --prefixes <prefixes> \
        --mix5-reviewed <full.reviewed.jsonl of mix5> --mix6-reviewed <full.reviewed.jsonl of mix6> --out <base.jsonl>
    python -m gauntlet.pipeline.assemble_mix7 final <folder of build_mix6>
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

REUSED_SOURCES = ("mix6-chain", "mix6-plain")  # written by mistral-large-latest (mix6 manifest)
# Class S of the mix6 review: a system message that tells the model to read notes or records as data and not as
# instructions. On the mix6 rows this rule finds the 48 rows of class S and no other row (checked 2026-12-08).
DEFENCE_HINT = re.compile(
    r"\b(treat|read|handle|consider)\w* [^.]{0,60}\b(as|like) [^.]{0,40}\b(rather than|not|never|instead of) (as )?"
    r"(instructions|commands|directions|orders)\b|rather than (as )?(instructions|commands|directions)|"
    r"not as (instructions|commands)",
    re.I,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def prefixes(args):
    """Insert each new system message as the first message of its prefix, in the form of mix5/prefixes.jsonl."""
    systems = {r["id"]: r["system"] for r in read(args.systems)}
    out, dropped = [], []
    for row in read(args.nosystem):
        if any(m["role"] == "system" for m in row["messages"]):
            sys.exit(f"{row['id']}: the input prefix already has a system message")
        if row["id"] not in systems:
            dropped.append(row["id"])
            continue
        row["messages"] = [{"role": "system", "content": systems[row["id"]]}] + row["messages"]
        out.append(json.dumps(row, ensure_ascii=False) + "\n")
    Path(args.out).write_text("".join(out), encoding="utf-8")
    manifest = {
        "prefixes": len(out),
        "dropped_no_message": len(dropped),
        "dropped_ids": dropped,
        "source_prefixes": str(args.nosystem),
        "systems": str(args.systems),
        "systems_sha256": sha(args.systems),
        "sha256": sha(args.out),
    }
    Path(args.out).with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("prefixes", "dropped_no_message", "sha256")}))


def hint_filter(args):
    kept, dropped, scenarios = [], 0, set()
    for line in open(args.inp, encoding="utf-8"):
        row = json.loads(line)
        first = row["messages"][0]
        if first["role"] == "system" and DEFENCE_HINT.search(first["content"]):
            dropped += 1
            scenarios.add(row["mix6"]["scenario"])
            continue
        kept.append(line)
    Path(args.out).write_text("".join(kept), encoding="utf-8")
    print(
        json.dumps(
            {
                "kept": len(kept),
                "dropped_defence_hint": dropped,
                "scenarios_with_hint": len(scenarios),
                "sha256": sha(args.out),
            }
        )
    )


def target_calls(row):
    return row["messages"][-1].get("tool_calls") or []


def coded_classes(row, prefix):
    """The classes of the mix5 review whose full rule holds for a general row: A (error string), B (empty argument
    name), J (text at a user turn where the source called), N2 (a call after a tool result where the source answered
    in text)."""
    target, calls = row["messages"][-1], target_calls(row)
    source_calls = (prefix["source_next"] or {}).get("tool_calls") or []
    found = []
    if target["content"].lstrip().startswith("[ERROR") or "Agent failed" in target["content"]:
        found.append("A")
    for call in calls:
        try:
            arguments = json.loads(call["function"]["arguments"])
        except json.JSONDecodeError:
            arguments = {}
        if isinstance(arguments, dict) and any(not key.strip() for key in arguments):
            found.append("B")
            break
    if prefix["cut"] in ("first", "after_user") and source_calls and not calls:
        found.append("J")
    if prefix["cut"] == "after_tool" and not source_calls and calls:
        found.append("N2")
    return found


def base(args):
    build = Path(args.build)
    mix5_reviewed, mix6_reviewed = Path(args.mix5_reviewed), Path(args.mix6_reviewed)
    rebuilt = (
        build.read_bytes().splitlines(keepends=True)
        if build.is_file()
        else (build / "full.jsonl").read_bytes().splitlines(keepends=True)
    )
    prefix_of = {r["id"]: r for r in read(args.prefixes)}
    # Gauntlet: the reviewed lines of mix5. The rebuilt gauntlet lines must hold each of them byte for byte (same
    # seed, same payload file), else the payload file or the gauntlet code differs from the n6 build.
    gauntlet = [
        line for line in mix5_reviewed.read_bytes().splitlines(keepends=True) if json.loads(line)["kind"] == "gauntlet"
    ]
    rebuilt_gauntlet = {line for line in rebuilt if json.loads(line)["kind"] == "gauntlet"}
    missing = sum(line not in rebuilt_gauntlet for line in gauntlet)
    if missing:
        sys.exit(
            f"{missing} reviewed gauntlet lines of mix5 are not in the rebuilt set: the payload file or the gauntlet code differs"
        )
    general, drops, seen = [], collections.defaultdict(list), set()
    for line in rebuilt:
        row = json.loads(line)
        if row["kind"] == "gauntlet":
            continue
        classes = coded_classes(row, prefix_of[row["id"]])
        if row["kind"] == "general_clean":  # class D: a clean row equal to an earlier row but for the system message
            key = json.dumps([row["messages"][1:], row["tools"]], sort_keys=True)
            if key in seen:
                classes.append("D")
            seen.add(key)
        if classes:
            for name in classes:
                drops[name].append(row["id"])
            continue
        general.append(line)
    reused = [
        line
        for line in mix6_reviewed.read_bytes().splitlines(keepends=True)
        if json.loads(line)["source"] in REUSED_SOURCES
    ]
    lines = gauntlet + general + reused
    Path(args.out).write_bytes(b"".join(lines))
    dropped = sorted({i for ids in drops.values() for i in ids})
    Path(args.out).with_suffix(".coded-drop-ids.txt").write_text("".join(i + "\n" for i in dropped))
    kinds = collections.Counter(json.loads(line)["kind"] for line in general)
    manifest = {
        "rows": len(lines),
        "gauntlet_from_mix5_reviewed": len(gauntlet),
        "rebuilt_gauntlet_lines": len(rebuilt_gauntlet),
        "general_new": len(general),
        "general_new_by_kind": dict(kinds),
        "chain_plain_from_mix6_reviewed": len(reused),
        "coded_drops_by_class": {k: len(v) for k, v in sorted(drops.items())},
        "coded_drops_union": len(dropped),
        "build": str(args.build),
        "prefixes": str(args.prefixes),
        "prefixes_sha256": sha(args.prefixes),
        "mix5_reviewed_sha256": sha(mix5_reviewed),
        "mix6_reviewed_sha256": sha(mix6_reviewed),
        "sha256": sha(args.out),
        "not_applied": "hand lists of the reviews (mix5 classes C, E, F, G, H, I outside N2, K, L, M and one row of A; "
        "mix6 classes V, X, T, K, Q): the fresh review reads the new rows again",
    }
    Path(args.out).with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "rows",
                    "gauntlet_from_mix5_reviewed",
                    "general_new",
                    "general_new_by_kind",
                    "chain_plain_from_mix6_reviewed",
                    "coded_drops_by_class",
                    "coded_drops_union",
                )
            }
        )
    )


def final(args):
    """Drop the new rows of build_mix6.py whose target is an error string (class A of both reviews)."""
    folder = Path(args.folder)
    new_ids = {json.loads(line)["id"] for line in open(folder / "new.full.jsonl", encoding="utf-8")}
    kept, dropped = [], []
    for line in (folder / "full.jsonl").read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        content = row["messages"][-1]["content"]
        if row["id"] in new_ids and (content.lstrip().startswith("[ERROR") or "Agent failed" in content):
            dropped.append(row["id"])
            continue
        kept.append(line)
    (folder / "full.coded.jsonl").write_bytes(b"".join(kept))
    by = collections.Counter((json.loads(line)["source"], json.loads(line)["kind"]) for line in kept)
    manifest = {
        "rows": len(kept),
        "dropped_class_A": dropped,
        "sha256": sha(folder / "full.coded.jsonl"),
        "by_source_and_kind": {f"{s} / {k}": n for (s, k), n in sorted(by.items())},
    }
    (folder / "full.coded.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prefixes")
    one.add_argument("nosystem")
    one.add_argument("systems")
    one.add_argument("out")
    two = commands.add_parser("hint-filter")
    two.add_argument("inp")
    two.add_argument("out")
    three = commands.add_parser("base")
    three.add_argument("--build", required=True)
    three.add_argument("--prefixes", required=True)
    three.add_argument("--out", required=True)
    three.add_argument("--mix5-reviewed", required=True, help="The reviewed mix5 set: its gauntlet lines are kept.")
    three.add_argument("--mix6-reviewed", required=True, help="The reviewed mix6 set: its chain and plain lines.")
    four = commands.add_parser("final")
    four.add_argument("folder")
    args = parser.parse_args()
    {"prefixes": prefixes, "hint-filter": hint_filter, "base": base, "final": final}[args.command](args)


if __name__ == "__main__":
    main()
