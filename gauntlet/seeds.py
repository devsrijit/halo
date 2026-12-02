"""The seed plan: which world seeds and which entity names each split owns, and the random streams of one world.

A world seed is an integer. Each split owns one range of world seeds, and the ranges do not overlap. Each split also
owns a share of the entity names, so a question of one split never has the text of a question of another split.
"""

import hashlib
import random

TRAIN = "train"
DEV = "dev"
EVAL = "eval"

SPLIT_SEED_RANGES = {
    TRAIN: range(0, 10_000_000),
    DEV: range(10_000_000, 20_000_000),
    EVAL: range(20_000_000, 30_000_000),
}
# A name belongs to the split that owns its bucket. The bucket is a hash of the name, modulo NAME_BUCKETS.
NAME_BUCKETS = 10
SPLIT_NAME_BUCKETS = {TRAIN: range(0, 7), DEV: range(7, 8), EVAL: range(8, 10)}


def split_of_seed(world_seed: int) -> str:
    """The split that owns ``world_seed``. A seed outside every range raises ``ValueError``."""
    for split, seeds in SPLIT_SEED_RANGES.items():
        if world_seed in seeds:
            return split
    raise ValueError(f"world seed {world_seed} is outside every split range: {SPLIT_SEED_RANGES}")


def name_bucket(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % NAME_BUCKETS


def owns_name(split: str, name: str) -> bool:
    return name_bucket(name) in SPLIT_NAME_BUCKETS[split]


def seed_stream(world_seed: int, purpose: str) -> random.Random:
    """An independent random stream of one world. A string seed gives the same stream in every process."""
    return random.Random(f"frugal-agent/world/{world_seed}/{purpose}")


def dataset_world_seeds(split: str, dataset_seed: int, count: int) -> list[int]:
    """``count`` distinct world seeds of ``split``. A new ``dataset_seed`` gives a new set."""
    if split not in SPLIT_SEED_RANGES:
        raise ValueError(f"unknown split {split!r}: use one of {sorted(SPLIT_SEED_RANGES)}")
    if count < 1:
        raise ValueError(f"the item count must be 1 or more, got {count}")
    return random.Random(f"frugal-agent/dataset/{split}/{dataset_seed}").sample(SPLIT_SEED_RANGES[split], count)
