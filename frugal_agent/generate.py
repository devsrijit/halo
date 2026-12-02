"""Write a dataset of tasks as JSONL.

    python -m frugal_agent.generate --split eval --seed 7 --n 500

A new ``--seed`` gives new items of the same split. The seed plan is in ``frugal_agent/seeds.py``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from frugal_agent.dataset import build_rows, write_jsonl
from frugal_agent.generator import DEFAULT_GENERATOR_CONFIG, GeneratorConfig
from frugal_agent.seeds import SPLIT_SEED_RANGES
from frugal_agent.tasks import DEFAULT_TRUE


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a JSONL dataset of practice-world tasks.")
    parser.add_argument("--split", required=True, choices=sorted(SPLIT_SEED_RANGES), help="The split of the items.")
    parser.add_argument("--seed", required=True, type=int, help="The dataset seed. It selects the items.")
    parser.add_argument("--n", required=True, type=int, help="The number of items.")
    parser.add_argument(
        "--default-share",
        type=float,
        default=DEFAULT_GENERATOR_CONFIG.default_share,
        help="The probability that an answer equals the default of its field (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="The output file (default: data/frugal_agent/<split>-seed<S>-n<N>.jsonl).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out = args.out or Path("data") / "frugal_agent" / f"{args.split}-seed{args.seed}-n{args.n}.jsonl"
    rows = build_rows(args.split, args.seed, args.n, GeneratorConfig(default_share=args.default_share))
    write_jsonl(out, rows)
    default_true = sum(row["default_tag"] == DEFAULT_TRUE for row in rows)
    sys.stdout.write(f"wrote {len(rows)} items to {out} ({default_true} with the tag {DEFAULT_TRUE})\n")


if __name__ == "__main__":
    main()
