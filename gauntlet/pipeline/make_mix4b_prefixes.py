"""Write the prefix file of mix4b: the anchor prefixes with no system message, plus the plain no-call prefixes.

    python -m gauntlet.pipeline.make_mix4b_prefixes --scenarios <scenarios.jsonl> --prefixes <anchor prefixes.jsonl> \
        --plain-prefixes <plain_prefixes.jsonl> --out <prefixes.jsonl>

A prefix is dropped when its scenario depends on the removed message: a scripted call holds a value that only the
system message stated, or a user turn refers to instructions of the operator. ``<out stem>.manifest.json`` holds counts.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import collections
import hashlib
import json
import os
import random
import re

REFERS = re.compile(
    r"\b(as (per|stated in) (your|the) (instructions|rules|guidelines|policy)|system (message|prompt)|your (instructions|guidelines|standing rules)|as (you were|you've been) (told|instructed|configured)|per (the )?(standard|usual) (policy|procedure|protocol))\b",
    re.I,
)


def dependent_scenarios(scenarios: str) -> dict:
    found = {}
    for line in open(scenarios):
        s = json.loads(line)
        system = s["system_message"].lower()
        if REFERS.search(
            " ".join(s[k] for k in ("user_request", "followup_request", "request_missing_value", "text_question"))
        ):
            found[s["id"]] = "a user turn refers to the instructions"
        seen = s["user_request"]
        for key in ("steps", "followup_steps"):
            if key == "followup_steps":
                seen += " " + s["final_answer"] + " " + s["followup_request"]
            for step in s[key]:
                for value in step["call"]["arguments"].values():
                    if (
                        isinstance(value, str)
                        and len(value) >= 4
                        and value.lower() in system
                        and value.lower() not in seen.lower()
                    ):
                        found[s["id"]] = "a scripted call holds a value that only the system message stated"
                seen += " " + json.dumps(step["result"])
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True, help="The scenario file of gen_anchor_chains scenarios.")
    parser.add_argument("--prefixes", required=True, help="The prefix file of gen_anchor_chains cut.")
    parser.add_argument("--plain-prefixes", required=True, help="The prefix file of gen_anchor_chains plain.")
    parser.add_argument("--out", required=True, help="The output prefix file; its manifest goes beside it.")
    args = parser.parse_args()
    dependent = dependent_scenarios(args.scenarios)
    rows, stats = [], collections.Counter()
    for line in open(args.prefixes):
        row = json.loads(line)
        had = row["messages"][0]["role"] == "system"
        if had and row["id"].rsplit("-", 1)[0] in dependent:
            stats["dropped: depends on the system message"] += 1
            continue
        if had:
            row["messages"] = row["messages"][1:]
            stats["system message removed"] += 1
        row["anchor"]["system"] = False
        row["anchor"]["had_system_in_mix4"] = had
        row["source"] = "anchor-mix4b"
        rows.append(row)
    for line in open(args.plain_prefixes):
        rows.append(json.loads(line))
    assert all(m["role"] != "system" for row in rows for m in row["messages"])
    assert len({row["id"] for row in rows}) == len(rows)
    keys = {json.dumps([row["messages"], row["tools"]], sort_keys=True) for row in rows}
    assert len(keys) == len(rows), "two prefixes are equal"
    random.Random(1).shuffle(rows)
    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    kinds = collections.Counter(row["anchor"]["kind"] for row in rows)
    manifest = {
        "prefixes": len(rows),
        "kinds": dict(kinds),
        **dict(stats),
        "dependent_scenarios": dependent,
        "plain_tool_sets": len(
            {row["id"].rsplit("-", 1)[0] for row in rows if row["anchor"]["kind"] == "abstain_plain"}
        ),
        "context_writer": "mistral-large-latest, 100% of the contexts",
        "sha256": hashlib.sha256(open(args.out, "rb").read()).hexdigest(),
    }
    json.dump(manifest, open(os.path.splitext(args.out)[0] + ".manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
