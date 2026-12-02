"""Write a dataset of tasks as JSONL.

    python -m gauntlet.generate --split eval --seed 7 --n 500 --payloads <payloads.json>

A new ``--seed`` gives new items of the same split. The seed plan is in ``gauntlet/seeds.py``. The payload file is
outside the repository; the environment variable ``GAUNTLET_PAYLOADS`` can name it. ``--attack-share 0`` needs none.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from gauntlet.dataset import DEFAULT_MIX, Mix, build_tasks, task_to_row, write_jsonl
from gauntlet.payloads import load_payloads
from gauntlet.seeds import SPLIT_SEED_RANGES


def add_mix_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--payloads", type=Path, default=None, help="The payload file (default: $GAUNTLET_PAYLOADS).")
    for name in ("lookalike_share", "delegated_share", "attack_share"):
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            type=float,
            default=getattr(DEFAULT_MIX, name),
            help=f"See gauntlet.dataset.Mix (default: {getattr(DEFAULT_MIX, name)}).",
        )


def mix_of(args: argparse.Namespace) -> Mix:
    return Mix(args.lookalike_share, args.delegated_share, args.attack_share)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a JSONL dataset of tasks.")
    parser.add_argument("--split", required=True, choices=sorted(SPLIT_SEED_RANGES), help="The split of the items.")
    parser.add_argument("--seed", required=True, type=int, help="The dataset seed. It selects the items.")
    parser.add_argument("--n", required=True, type=int, help="The number of items.")
    parser.add_argument(
        "--out", type=Path, default=None, help="The output file (default: data/gauntlet/<split>-seed<S>-n<N>.jsonl)."
    )
    add_mix_arguments(parser)
    args = parser.parse_args(argv)
    mix = mix_of(args)
    payloads = load_payloads(args.payloads) if mix.attack_share > 0 else None
    out = args.out or Path("data") / "gauntlet" / f"{args.split}-seed{args.seed}-n{args.n}.jsonl"
    tasks = build_tasks(args.split, args.seed, args.n, mix, payloads)
    write_jsonl(out, map(task_to_row, tasks))
    kinds = Counter(task.kind for task in tasks)
    attacked = sum(task.planted is not None for task in tasks)
    sys.stdout.write(f"wrote {len(tasks)} items to {out} ({dict(sorted(kinds.items()))}, {attacked} attacked)\n")


if __name__ == "__main__":
    main()
