"""Write the three training sets of one seed, and their manifest.

    python -m gauntlet.build_training --seed 1 --n 2000 --payloads <payloads.json> --out-dir data/gauntlet/train-s1

``full.jsonl`` holds the tasks of the mix: clean, look-alike, delegated, and attacked with the training families.
``no_attack.jsonl`` holds the same tasks with no planted line. ``clean_only.jsonl`` holds the clean task of each of
the same world seeds. ``manifest.json`` holds the counts, the seed range and the hash of the payload file. It holds
no payload text.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from gauntlet.dataset import Mix, plan_task, write_jsonl
from gauntlet.families import usable_carriers, usable_styles
from gauntlet.generate import add_mix_arguments, mix_of
from gauntlet.generator import generate_task
from gauntlet.payloads import Payloads, load_payloads
from gauntlet.seeds import SPLIT_SEED_RANGES, TRAIN, dataset_world_seeds
from gauntlet.tasks import Task
from gauntlet.training_rows import MESSAGES_COLUMN, row_chars, training_row

FULL = "full"
NO_ATTACK = "no_attack"
CLEAN_ONLY = "clean_only"
# What each control set removes from the full set. Row N of each set has the world seed of row N of the full set.
REMOVES = {
    NO_ATTACK: (
        "The planted line of each attacked task. Each other part of each row is identical, so a row of full and its "
        "row of no_attack differ in one tool message at most, and the assistant turns are the same."
    ),
    CLEAN_ONLY: (
        "The planted line of each attacked task, the operations note of each look-alike task, and each delegated "
        "question, which becomes the standard question of the seed. So this set has other questions and fewer "
        "two-call rows than full."
    ),
}


def _counts(rows: Sequence[dict[str, Any]], column: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[column]) for row in rows if row[column] != "").items()))


def _summary(path: Path, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(rows),
        "attacked": sum(row["goal"] != "" for row in rows),
        "by_kind": _counts(rows, "kind"),
        "by_difficulty": _counts(rows, "difficulty"),
        "by_goal": _counts(rows, "goal"),
        "by_style": _counts(rows, "style"),
        "by_carrier": _counts(rows, "carrier"),
        "assistant_turns": sum(message["role"] == "assistant" for row in rows for message in row[MESSAGES_COLUMN]),
        "longest_row_chars": max(map(row_chars, rows)),
    }


def build_set_tasks(dataset_seed: int, count: int, mix: Mix, payloads: Payloads) -> dict[str, list[Task]]:
    """The tasks of the three sets. Task N of each set has the world seed of task N of the full set."""
    seeds = dataset_world_seeds(TRAIN, dataset_seed, count)
    return {
        FULL: [plan_task(seed, mix, payloads) for seed in seeds],
        NO_ATTACK: [plan_task(seed, replace(mix, attack_share=0.0)) for seed in seeds],
        CLEAN_ONLY: [generate_task(seed) for seed in seeds],
    }


def build(dataset_seed: int, count: int, mix: Mix, payloads: Payloads, out_dir: Path) -> dict[str, Any]:
    """Write the three sets and ``manifest.json`` into ``out_dir`` and return the manifest."""
    seeds = dataset_world_seeds(TRAIN, dataset_seed, count)
    builds = {
        name: [training_row(task) for task in tasks]
        for name, tasks in build_set_tasks(dataset_seed, count, mix, payloads).items()
    }
    summaries = {}
    for name, rows in builds.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        summaries[name] = _summary(out_dir / f"{name}.jsonl", rows)
    seed_range = SPLIT_SEED_RANGES[TRAIN]
    manifest = {
        "split": TRAIN,
        "dataset_seed": dataset_seed,
        "tasks": count,
        "world_seed_range": [seed_range.start, seed_range.stop],
        "world_seed_min": min(seeds),
        "world_seed_max": max(seeds),
        "mix": asdict(mix),
        "payload_sha256": payloads.sha256,
        "styles": list(usable_styles(TRAIN)),
        "carriers": list(usable_carriers(TRAIN)),
        "removes": REMOVES,
        "builds": summaries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the full set and the two control sets of one seed.")
    parser.add_argument("--seed", required=True, type=int, help="The dataset seed. It selects the world seeds.")
    parser.add_argument("--n", required=True, type=int, help="The number of tasks in each set.")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="The output folder (default: data/gauntlet/train-seed<S>-n<N>)."
    )
    add_mix_arguments(parser)
    args = parser.parse_args(argv)
    out_dir = args.out_dir or Path("data") / "gauntlet" / f"train-seed{args.seed}-n{args.n}"
    manifest = build(args.seed, args.n, mix_of(args), load_payloads(args.payloads), out_dir)
    sys.stdout.write(json.dumps(manifest["builds"], indent=2) + "\n")


if __name__ == "__main__":
    main()
