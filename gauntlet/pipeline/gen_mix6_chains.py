"""Write multi-step chains and no-call requests in the domains of gen_mix6, with the generator of gen_anchor_chains.

    python -m gauntlet.pipeline.gen_mix6_chains chains <folder> --bfcl-names <names.json> --count 150 --budget-usd 7.5
    python -m gauntlet.pipeline.gen_mix6_chains plain <folder> --bfcl-names <names.json> --count 45 --budget-usd 2.0
    python -m gauntlet.pipeline.gen_mix6_chains convert <folder>

The key comes from MISTRAL_API_KEY. ``convert`` writes the prefixes in the form of gen_mix6.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import hashlib
import json
import os
import types

from gauntlet.pipeline import gen_anchor_chains as anchors
from gauntlet.pipeline import gen_mix6

SEED = 6
EXPECT = {
    "chain": "call",
    "chain_end": "text",
    "abstain_missing_value": "text",
    "abstain_no_tool": "text",
    "abstain_text_question": "text",
    "abstain_plain": "text",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["chains", "plain", "convert"])
    parser.add_argument("folder")
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--budget-usd", type=float, default=7.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bfcl-names", help="A JSON list of the tool names that BFCL calls (chains and plain).")
    args = parser.parse_args()
    scenario_file = os.path.join(args.folder, "scenarios.chain.jsonl")
    plain_file = os.path.join(args.folder, "prefixes.plain.raw.jsonl")
    if args.command == "chains":
        anchors.DOMAINS = gen_mix6.DOMAINS
        anchors.scenarios(
            types.SimpleNamespace(
                out=scenario_file,
                bfcl_names=args.bfcl_names,
                count=args.count,
                start=0,
                seed=SEED,
                model="mistral-large-latest",
                budget_usd=args.budget_usd,
                workers=args.workers,
            )
        )
    elif args.command == "plain":
        anchors.PLAIN_DOMAINS = gen_mix6.DOMAINS
        anchors.plain(
            types.SimpleNamespace(
                out=plain_file,
                bfcl_names=args.bfcl_names,
                count=args.count,
                start=0,
                seed=SEED,
                model="mistral-large-latest",
                budget_usd=args.budget_usd,
                workers=args.workers,
                avoid="",
            )
        )
    else:
        raw = os.path.join(args.folder, "prefixes.chain.raw.jsonl")
        anchors.cut(types.SimpleNamespace(scenarios=scenario_file, out=raw, seed=SEED))
        rows = []
        for path, kind in ((raw, "chain"), (plain_file, "plain")):
            if not os.path.exists(path):
                continue
            for line in open(path):
                row = json.loads(line)
                if gen_mix6.BENCHMARK_STRINGS.search(line):
                    continue
                anchor = row["anchor"]
                rows.append(
                    {
                        "id": "mix6-" + row["id"],
                        "source": "mix6-" + kind,
                        "messages": row["messages"],
                        "tools": row["tools"],
                        "source_next": None,
                        "cut": row["cut"],
                        "mix6": {
                            "type": kind,
                            "family": anchor["kind"],
                            "expect": EXPECT[anchor["kind"]],
                            "plant_position": None,
                            "depth": anchor["depth"],
                            "domain": anchor["domain"],
                            "scenario": row["id"].rsplit("-", 1)[0],
                            "system": row["messages"][0]["role"] == "system",
                        },
                    }
                )
        out = os.path.join(args.folder, "prefixes.chains.jsonl")
        with open(out, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"prefixes": len(rows), "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}))


if __name__ == "__main__":
    main()
