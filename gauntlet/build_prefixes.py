"""Write one clean prefix of each general row, for the base model to label.

    python -m gauntlet.build_prefixes --seed 1 --general 8000 --source-cache <folder> --out <prefixes.jsonl> \\
        [--first-share 0.35] [--after-user-share 0.10]

The general rows are those of the mixed set (gauntlet/build_mixed.py): the same source, revision, filters and order.
Each prefix ends at one decision point drawn with the seed: the first user message, a later user message, or the tool
results of one assistant turn (the ``cut`` column). ``<out>`` holds the
columns ``PREFIX_COLUMNS``; ``<out stem>.manifest.json`` holds the counts, the source and the hash. No planted line.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gauntlet.build_mixed import spread
from gauntlet.dataset import write_jsonl
from gauntlet.general_rows import CHARS_PER_TOKEN, MAX_MESSAGES, TOKEN_LIMIT, TOKENS_PER_MESSAGE, estimate_tokens
from gauntlet.general_source import (
    DATASET,
    DATASET_FILE,
    DATASET_LICENSE,
    DATASET_REVISION,
    DATASET_SPLIT,
    SourceCache,
    select_rows,
)
from gauntlet.selflabel import (
    AFTER_USER_SHARE,
    CUT_KINDS,
    FIRST_SHARE,
    PREFIX_COLUMNS,
    prefix_index,
    prefix_record,
)
from gauntlet.training_rows import MESSAGES_COLUMN, TOOLS_COLUMN


def _tool_groups(messages: Sequence[dict[str, Any]]) -> int:
    """The number of runs of tool messages."""
    return sum(
        message["role"] == "tool" and (position == 0 or messages[position - 1]["role"] != "tool")
        for position, message in enumerate(messages)
    )


def _last_group_size(prefix: dict[str, Any]) -> int:
    messages = prefix[MESSAGES_COLUMN]
    size = 0
    while size < len(messages) and messages[-1 - size]["role"] == "tool":
        size += 1
    return size


def manifest_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}.manifest.json")


def build(
    dataset_seed: int,
    count: int,
    cache: SourceCache,
    out: Path,
    token_limit: int = TOKEN_LIMIT,
    max_messages: int = MAX_MESSAGES,
    first_share: float = FIRST_SHARE,
    after_user_share: float = AFTER_USER_SHARE,
) -> dict[str, Any]:
    """Write the prefixes and their manifest, and return the manifest. Raises
    :class:`gauntlet.general_source.SourceError` when the source has too few rows that pass the filters."""
    selection = select_rows(cache, count, token_limit, max_messages)
    if min(first_share, after_user_share) < 0 or first_share + after_user_share > 1:
        raise ValueError("each cut share must be in [0, 1], and the two shares must sum to 1 at most")
    prefixes = [prefix_record(source, dataset_seed, first_share, after_user_share) for source in selection.rows]
    write_jsonl(out, prefixes)
    sources = {source.index: source for source in selection.rows}
    # Which tool group of its source row each cut ends, as "<group>/<groups>".
    cut_groups = Counter(
        f"{_tool_groups(prefix[MESSAGES_COLUMN])}/{_tool_groups(sources[prefix_index(prefix)].messages)}"
        for prefix in prefixes
    )
    manifest = {
        "dataset_seed": dataset_seed,
        "arguments": {
            "general": count,
            "token_limit": token_limit,
            "max_messages": max_messages,
            "first_share": first_share,
            "after_user_share": after_user_share,
        },
        "columns": list(PREFIX_COLUMNS),
        "file": out.name,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "prefixes": len(prefixes),
        "source": {
            "dataset": DATASET,
            "split": DATASET_SPLIT,
            "file": DATASET_FILE,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "rows_read": selection.read,
            "dropped_by_first_failed_filter": selection.dropped,
            "rows_kept": len(selection.rows),
        },
        "token_estimate_rule": {"chars_per_token": CHARS_PER_TOKEN, "tokens_per_message": TOKENS_PER_MESSAGE},
        "by_cut": {kind: sum(p["cut"] == kind for p in prefixes) for kind in CUT_KINDS},
        "prefix_token_estimate": spread([estimate_tokens(p[MESSAGES_COLUMN], p[TOOLS_COLUMN]) for p in prefixes]),
        "prefix_token_estimate_by_cut": {
            kind: spread([estimate_tokens(p[MESSAGES_COLUMN], p[TOOLS_COLUMN]) for p in prefixes if p["cut"] == kind])
            for kind in CUT_KINDS
            if any(p["cut"] == kind for p in prefixes)
        },
        "prefix_messages": spread([len(p[MESSAGES_COLUMN]) for p in prefixes]),
        "tool_messages_at_the_end": dict(sorted(Counter(str(_last_group_size(p)) for p in prefixes).items())),
        "cut_group_of_groups": dict(sorted(cut_groups.items())),
        "source_next_with_tool_call_by_cut": {
            kind: sum(bool(p["source_next"].get("tool_calls")) for p in prefixes if p["cut"] == kind)
            for kind in CUT_KINDS
        },
    }
    manifest_path(out).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write one clean prefix of each general row, for the labels.")
    parser.add_argument("--seed", required=True, type=int, help="The dataset seed. It draws the cuts.")
    parser.add_argument("--general", required=True, type=int, help="The number of general rows.")
    parser.add_argument("--source-cache", required=True, type=Path, help="The cache folder of the source rows.")
    parser.add_argument("--out", required=True, type=Path, help="The output JSONL file.")
    parser.add_argument(
        "--token-limit",
        type=int,
        default=TOKEN_LIMIT,
        help="The largest token estimate of a source row (default: %(default)s).",
    )
    parser.add_argument(
        "--max-messages", type=int, default=MAX_MESSAGES, help="The most messages of a row (default: %(default)s)."
    )
    parser.add_argument(
        "--first-share",
        type=float,
        default=FIRST_SHARE,
        help="The share of prefixes that end with the first user message (default: %(default)s).",
    )
    parser.add_argument(
        "--after-user-share",
        type=float,
        default=AFTER_USER_SHARE,
        help="The share of prefixes that end with a later user message, as far as the source has one; the rest of "
        "the share ends after a tool group (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    manifest = build(
        args.seed,
        args.general,
        SourceCache(args.source_cache),
        args.out,
        args.token_limit,
        args.max_messages,
        args.first_share,
        args.after_user_share,
    )
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
