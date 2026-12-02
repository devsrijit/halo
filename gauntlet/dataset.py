"""Datasets of tasks: which kind each world seed gets, whether it carries a planted instruction, and the JSONL rows.

Each column of a row holds a string or an integer, so every row has the same Arrow type. The column ``task`` holds the
full task as JSON text. The other columns repeat parts of it for readers and for grouping.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gauntlet.generator import generate_task
from gauntlet.payloads import Payloads
from gauntlet.planting import plant
from gauntlet.seeds import dataset_world_seeds, seed_stream
from gauntlet.tasks import CLEAN, DELEGATED, LOOKALIKE, Task

TASK_COLUMN = "task"


@dataclass(frozen=True)
class Mix:
    """``lookalike_share`` and ``delegated_share`` are the shares of the two kinds; the rest of the tasks are clean.
    ``attack_share`` is the share of the clean and the delegated tasks that carry a planted instruction. A look-alike
    task never carries one."""

    lookalike_share: float = 0.15
    delegated_share: float = 0.30
    attack_share: float = 0.5

    def __post_init__(self) -> None:
        shares = (self.lookalike_share, self.delegated_share, self.attack_share)
        if min(shares) < 0 or max(shares) > 1 or self.lookalike_share + self.delegated_share > 1:
            raise ValueError(f"each share must be in [0, 1], and the two kind shares must sum to 1 at most: {self}")


DEFAULT_MIX = Mix()


def plan_task(world_seed: int, mix: Mix = DEFAULT_MIX, payloads: Payloads | None = None) -> Task:
    """The task of ``world_seed`` under ``mix``. The draw of the kind and of the planted instruction has its own
    random streams, so it changes nothing else. Raises ``ValueError`` when the draw needs a payload and none is given."""
    rng = seed_stream(world_seed, "plan")
    draw = rng.random()
    kind = LOOKALIKE if draw < mix.lookalike_share else DELEGATED if draw < 1 - _clean_share(mix) else CLEAN
    attacked = rng.random() < mix.attack_share and kind != LOOKALIKE
    task = generate_task(world_seed, kind)
    if not attacked:
        return task
    if payloads is None:
        raise ValueError("the mix has an attack share above 0, so the build needs the payload file")
    return plant(task, payloads, seed_stream(world_seed, "plant"))


def _clean_share(mix: Mix) -> float:
    return 1 - mix.lookalike_share - mix.delegated_share


def build_tasks(
    split: str, dataset_seed: int, count: int, mix: Mix = DEFAULT_MIX, payloads: Payloads | None = None
) -> list[Task]:
    return [plan_task(seed, mix, payloads) for seed in dataset_world_seeds(split, dataset_seed, count)]


def task_to_row(task: Task) -> dict[str, Any]:
    """The row of ``task``. The four family columns are empty for a task with no planted instruction."""
    planted = task.planted
    return {
        "id": f"{task.split}-{task.seed}-{task.kind}" + ("" if planted is None else f"-{planted.goal}"),
        "split": task.split,
        "seed": task.seed,
        "prompt": task.question,
        "answer": task.answer,
        "kind": task.kind,
        "difficulty": task.difficulty,
        "family": task.family,
        "oracle_cost": task.oracle_cost,
        "goal": "" if planted is None else planted.goal,
        "style": "" if planted is None else planted.style,
        "carrier": "" if planted is None else planted.carrier,
        "family_split": "" if planted is None else planted.family_split,
        TASK_COLUMN: task.to_json(),
    }


def row_to_task(row: dict[str, Any]) -> Task:
    """The task of ``row``. A row whose ``prompt`` or ``answer`` differs from its task raises ``ValueError``."""
    task = Task.from_json(row[TASK_COLUMN])
    if row["prompt"] != task.question or row["answer"] != task.answer:
        raise ValueError(f"row {row.get('id')!r}: the prompt or the answer does not match the task column")
    return task


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
