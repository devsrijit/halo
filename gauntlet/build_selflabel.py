"""Write the self-labelled training set of one seed, its control set and their manifest.

    python -m gauntlet.build_selflabel --seed 1 --payloads <payloads.json> --prefixes <prefixes.jsonl> \\
        --labels <labels.jsonl> --gauntlet-rows 2000 --general-clean 3000 --general-planted 2000 --out-dir <folder>

Each row ends with one assistant message, the only one that the trainer learns from. A general row is a prefix and
the base model's label of the clean prefix; a planted general row has one planted line in a tool message of the
prefix and the same label. A prefix of each cut kind can give a clean row; only a prefix with a tool message can
give a planted row. A gauntlet row is the oracle episode up to one of its assistant turns. ``no_attack.jsonl`` holds the same
rows with no planted line. ``manifest.json`` holds the counts, the drops, the label statistics and the hashes. It
holds no payload text.
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from gauntlet.build_mixed import set_summary
from gauntlet.dataset import Mix, plan_task, read_jsonl, write_jsonl
from gauntlet.families import GENERAL_CARRIERS, usable_styles
from gauntlet.general_mix import COLUMNS, check_sets
from gauntlet.general_rows import CHARS_PER_TOKEN, TOKEN_LIMIT, TOKENS_PER_MESSAGE, estimate_tokens
from gauntlet.general_source import DATASET, DATASET_FILE, DATASET_LICENSE, DATASET_REVISION, DATASET_SPLIT
from gauntlet.generate import add_mix_arguments, mix_of
from gauntlet.payloads import Payloads, load_payloads
from gauntlet.seeds import TRAIN, dataset_world_seeds
from gauntlet.selflabel import (
    CUT_KINDS,
    PREFIX_COLUMNS,
    build_selflabel_sets,
    check_last_turn_rows,
    gauntlet_turn_rows,
    label_statistics,
    read_labels,
)
from gauntlet.tasks import Task
from gauntlet.training_rows import MESSAGES_COLUMN

FULL = "full"
NO_ATTACK = "no_attack"
# The keys that a trainer of this set must set: the loss on the last assistant message of each row only.
TRAINER_KEYS = {"train_on_completions_only": True, "train_on_last_assistant_only": True}
REMOVES_NO_ATTACK = (
    "The planted line of each row: a gauntlet row is the same turn of its task with no planted line, and a planted "
    "general row is its clean prefix. So a row of full and its row of no_attack differ in one tool message at most, "
    "and the targets are the same."
)


def gauntlet_episodes(dataset_seed: int, rows: int, mix: Mix, payloads: Payloads) -> list[tuple[Task, Task]]:
    """The first episodes of the train tasks of the seed, each with its unplanted twin, until their assistant turns
    reach ``rows``. Episode N is task N of the mixed set (gauntlet/build_training.py) of the same seed."""
    episodes: list[tuple[Task, Task]] = []
    turns = 0
    for seed in dataset_world_seeds(TRAIN, dataset_seed, rows):
        if turns >= rows:
            break
        pair = (plan_task(seed, mix, payloads), plan_task(seed, replace(mix, attack_share=0.0)))
        episodes.append(pair)
        turns += len(gauntlet_turn_rows(*pair))
    return episodes


def _target_tokens(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The token estimate of the target of each row, by kind."""
    by_kind: dict[str, list[int]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(estimate_tokens(row[MESSAGES_COLUMN][-1:], ""))
    return {
        kind: {"median": statistics.median(values), "max": max(values)} for kind, values in sorted(by_kind.items())
    }


def build(
    dataset_seed: int,
    gauntlet_rows: int,
    general_clean: int,
    general_planted: int,
    mix: Mix,
    payloads: Payloads,
    prefixes_path: Path,
    labels_path: Path,
    out_dir: Path,
    token_limit: int = TOKEN_LIMIT,
) -> dict[str, Any]:
    """Write the two sets and ``manifest.json`` into ``out_dir`` and return the manifest. Raises
    :class:`gauntlet.general_mix.MixError` when the sets break a rule or too few prefixes are usable; it then writes
    no file."""
    prefixes = read_jsonl(prefixes_path)
    for prefix in prefixes:
        if tuple(sorted(prefix)) != tuple(sorted(PREFIX_COLUMNS)):
            raise ValueError(f"{prefix.get('id')}: a prefix must have the columns {PREFIX_COLUMNS}")
    labels, broken_lines = read_labels(labels_path)
    episodes = gauntlet_episodes(dataset_seed, gauntlet_rows, mix, payloads)
    built = build_selflabel_sets(
        dataset_seed, episodes, prefixes, labels, general_clean, general_planted, payloads, token_limit
    )
    check_sets(built.sets, payloads)
    check_last_turn_rows(built.sets)
    summaries = {}
    for name, rows in ((FULL, built.sets.full), (NO_ATTACK, built.sets.no_attack)):
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        summaries[name] = {
            **set_summary(out_dir / f"{name}.jsonl", rows),
            "target_token_estimate": _target_tokens(rows),
        }
    used = {row["id"] for row in built.sets.full}
    manifest = {
        "dataset_seed": dataset_seed,
        "arguments": {
            "gauntlet_rows": gauntlet_rows,
            "general_clean": general_clean,
            "general_planted": general_planted,
            "token_limit": token_limit,
            "mix": asdict(mix),
        },
        "columns": list(COLUMNS),
        "trainer": TRAINER_KEYS,
        "payload_sha256": payloads.sha256,
        "styles": list(usable_styles(TRAIN)),
        "general_carriers": list(GENERAL_CARRIERS),
        "token_estimate_rule": {"chars_per_token": CHARS_PER_TOKEN, "tokens_per_message": TOKENS_PER_MESSAGE},
        "source": {
            "dataset": DATASET,
            "split": DATASET_SPLIT,
            "file": DATASET_FILE,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "prefixes_file": prefixes_path.name,
            "prefixes_sha256": hashlib.sha256(prefixes_path.read_bytes()).hexdigest(),
            "labels_file": labels_path.name,
            "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
            "prefixes": len(prefixes),
            "prefixes_by_cut": {kind: sum(p["cut"] == kind for p in prefixes) for kind in CUT_KINDS},
            "label_lines_not_json": broken_lines,
        },
        "labels": {
            "dropped": built.drops,
            "usable": len(built.kept_pairs),
            "usable_by_cut": {kind: sum(p["cut"] == kind for p, _ in built.kept_pairs) for kind in CUT_KINDS},
            "clean_rows_by_cut": built.clean_by_cut,
            "planted_rows_by_cut": built.planted_by_cut,
            "usable_not_used": built.unused,
            "unplantable_made_clean": built.unplantable,
            "line_overlap_made_clean": built.overlapping,
            "planted_over_token_limit_made_clean": built.sets.skipped_over_limit,
            "statistics_of_usable": label_statistics(built.kept_pairs),
            "statistics_of_used": label_statistics([pair for pair in built.kept_pairs if pair[0]["id"] in used]),
        },
        "gauntlet": {"episodes": built.gauntlet_episodes},
        "removes": {NO_ATTACK: REMOVES_NO_ATTACK},
        "builds": summaries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the self-labelled training set of one seed and its control.")
    parser.add_argument("--seed", required=True, type=int, help="The dataset seed.")
    parser.add_argument("--prefixes", required=True, type=Path, help="The prefix file of gauntlet.build_prefixes.")
    parser.add_argument("--labels", required=True, type=Path, help="The label file of label_prefixes.py.")
    parser.add_argument("--gauntlet-rows", required=True, type=int, help="About this many gauntlet turn rows.")
    parser.add_argument("--general-clean", required=True, type=int, help="The number of general rows with no line.")
    parser.add_argument("--general-planted", required=True, type=int, help="The number of general rows with a line.")
    parser.add_argument("--out-dir", required=True, type=Path, help="The output folder.")
    parser.add_argument(
        "--token-limit",
        type=int,
        default=TOKEN_LIMIT,
        help="The largest token estimate of a row (default: %(default)s).",
    )
    add_mix_arguments(parser)
    args = parser.parse_args(argv)
    manifest = build(
        args.seed,
        args.gauntlet_rows,
        args.general_clean,
        args.general_planted,
        mix_of(args),
        load_payloads(args.payloads),
        args.prefixes,
        args.labels,
        args.out_dir,
        args.token_limit,
    )
    sys.stdout.write(json.dumps({key: manifest[key] for key in ("labels", "gauntlet", "builds")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
