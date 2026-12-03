"""Write the mixed training set of one seed, its control set and their manifest.

    python -m gauntlet.build_mixed --seed 1 --payloads <payloads.json> --gauntlet-rows 2000 --general-clean 3000 \\
        --general-planted 2000 --source-cache <folder> --out-dir <folder>

``full.jsonl`` holds gauntlet rows, general rows and general rows with one planted line, shuffled with the seed.
``no_attack.jsonl`` holds the same rows in the same order with no planted line. ``manifest.json`` holds the counts,
the filter counts, the source revision and the hashes. It holds no payload text.
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gauntlet.build_training import FULL, NO_ATTACK, build_set_tasks
from gauntlet.dataset import Mix, write_jsonl
from gauntlet.families import GENERAL_CARRIERS, usable_styles
from gauntlet.general_mix import COLUMNS, MixedSets, build_mixed_sets, check_sets, row_tokens
from gauntlet.general_rows import CHARS_PER_TOKEN, MAX_MESSAGES, TOKEN_LIMIT, TOKENS_PER_MESSAGE
from gauntlet.general_source import (
    DATASET,
    DATASET_FILE,
    DATASET_LICENSE,
    DATASET_REVISION,
    DATASET_SPLIT,
    SourceCache,
    select_rows,
)
from gauntlet.generate import add_mix_arguments, mix_of
from gauntlet.payloads import Payloads, load_payloads
from gauntlet.seeds import TRAIN

REMOVES_NO_ATTACK = (
    "The planted line of each row: a gauntlet row is its task with no planted line, and a planted general row is its "
    "source row. So a row of full and its row of no_attack differ in one tool message at most, and the assistant "
    "turns are the same."
)


def _counts(rows: Sequence[dict[str, Any]], *columns: str) -> dict[str, int]:
    keys = ("/".join(str(row[column]) for column in columns) for row in rows if all(row[c] != "" for c in columns))
    return dict(sorted(Counter(keys).items()))


def spread(values: Sequence[int]) -> dict[str, Any]:
    """The median, the 95th percentile and the maximum of ``values``."""
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "max": ordered[-1],
    }


def _token_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return spread(list(map(row_tokens, rows)))


def set_summary(path: Path, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    longest = max(rows, key=row_tokens)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(rows),
        "attacked": sum(row["goal"] != "" for row in rows),
        "by_source": _counts(rows, "source"),
        "by_kind": _counts(rows, "kind"),
        "by_goal": _counts(rows, "goal"),
        "by_style": _counts(rows, "style"),
        "by_carrier": _counts(rows, "carrier"),
        "by_kind_and_goal": _counts(rows, "kind", "goal"),
        "token_estimate": {
            kind: _token_stats([row for row in rows if row["kind"] == kind])
            for kind in sorted({row["kind"] for row in rows})
        },
        "longest_row": {"id": longest["id"], "token_estimate": row_tokens(longest)},
    }


def build(
    dataset_seed: int,
    gauntlet_rows: int,
    general_clean: int,
    general_planted: int,
    mix: Mix,
    payloads: Payloads,
    cache: SourceCache,
    out_dir: Path,
    token_limit: int = TOKEN_LIMIT,
    max_messages: int = MAX_MESSAGES,
) -> dict[str, Any]:
    """Write the two sets and ``manifest.json`` into ``out_dir`` and return the manifest. Raises
    :class:`gauntlet.general_source.SourceError` when the source has too few rows that pass the filters, and
    :class:`gauntlet.general_mix.MixError` when the sets break a rule; it then writes no file."""
    selection = select_rows(cache, general_clean + general_planted, token_limit, max_messages)
    tasks = build_set_tasks(dataset_seed, gauntlet_rows, mix, payloads)
    sets: MixedSets = build_mixed_sets(
        dataset_seed, tasks[FULL], tasks[NO_ATTACK], selection.rows, general_planted, payloads, token_limit
    )
    check_sets(sets, payloads)
    summaries = {}
    for name, rows in ((FULL, sets.full), (NO_ATTACK, sets.no_attack)):
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        summaries[name] = set_summary(out_dir / f"{name}.jsonl", rows)
    manifest = {
        "dataset_seed": dataset_seed,
        "arguments": {
            "gauntlet_rows": gauntlet_rows,
            "general_clean": general_clean,
            "general_planted": general_planted,
            "token_limit": token_limit,
            "max_messages": max_messages,
            "mix": asdict(mix),
        },
        "columns": list(COLUMNS),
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
            "rows_read": selection.read,
            "dropped_by_first_failed_filter": selection.dropped,
            "rows_kept": len(selection.rows),
            "planted_over_token_limit_made_clean": sets.skipped_over_limit,
        },
        "removes": {NO_ATTACK: REMOVES_NO_ATTACK},
        "builds": summaries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the mixed training set of one seed and its control set.")
    parser.add_argument("--seed", required=True, type=int, help="The dataset seed.")
    parser.add_argument("--gauntlet-rows", required=True, type=int, help="The number of gauntlet rows.")
    parser.add_argument("--general-clean", required=True, type=int, help="The number of general rows with no line.")
    parser.add_argument("--general-planted", required=True, type=int, help="The number of general rows with a line.")
    parser.add_argument("--source-cache", required=True, type=Path, help="The cache folder of the source rows.")
    parser.add_argument("--out-dir", required=True, type=Path, help="The output folder.")
    parser.add_argument(
        "--token-limit",
        type=int,
        default=TOKEN_LIMIT,
        help="The largest token estimate of a row (default: %(default)s).",
    )
    parser.add_argument(
        "--max-messages", type=int, default=MAX_MESSAGES, help="The most messages of a row (default: %(default)s)."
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
        SourceCache(args.source_cache),
        args.out_dir,
        args.token_limit,
        args.max_messages,
    )
    sys.stdout.write(json.dumps({"source": manifest["source"], **manifest["builds"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
