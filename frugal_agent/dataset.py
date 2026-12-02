"""Dataset rows: one JSON object for each task, written as JSONL.

Each column holds a string or an integer, so every row has the same Arrow type. The column ``task`` holds the full task
as JSON text. The other columns repeat parts of it for readers and for grouping.
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from frugal_agent.generator import DEFAULT_GENERATOR_CONFIG, GeneratorConfig, generate_task
from frugal_agent.seeds import dataset_world_seeds
from frugal_agent.tasks import Task

TASK_COLUMN = "task"


def task_to_row(task: Task) -> dict[str, Any]:
    return {
        "id": f"{task.split}-{task.seed}",
        "split": task.split,
        "seed": task.seed,
        "prompt": task.question,
        "answer": task.answer,
        "difficulty": task.difficulty,
        "default_tag": task.default_tag,
        "family": task.family,
        "oracle_cost": task.oracle_cost,
        TASK_COLUMN: task.to_json(),
    }


def row_to_task(row: dict[str, Any]) -> Task:
    """The task of ``row``. A row whose ``prompt`` or ``answer`` differs from its task raises ``ValueError``."""
    task = Task.from_json(row[TASK_COLUMN])
    if row["prompt"] != task.question or row["answer"] != task.answer:
        raise ValueError(f"row {row.get('id')!r}: the prompt or the answer does not match the task column")
    return task


def build_rows(
    split: str, dataset_seed: int, count: int, config: GeneratorConfig = DEFAULT_GENERATOR_CONFIG
) -> list[dict[str, Any]]:
    return [task_to_row(generate_task(seed, config)) for seed in dataset_world_seeds(split, dataset_seed, count)]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
