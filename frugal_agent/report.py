"""Grade the trajectory file of a Halo environment eval and print the aggregate metrics.

    python -m frugal_agent.report --trajectories run.jsonl --dataset eval.jsonl

``run.jsonl`` is the file that ``--save_trajectories`` of the eval writes. The grading needs no API key.
"""

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from frugal_agent.dataset import read_jsonl, row_to_task
from frugal_agent.grading import Grade, grade_episode
from frugal_agent.metrics import aggregate
from frugal_agent.tasks import Task
from frugal_agent.transcripts import episode_from_messages

_EPISODE_RECORD = "episode"


@dataclass(frozen=True)
class TrajectoryGrades:
    """``generation_errors`` counts the records with no verdict; they get no grade. ``raised_episodes`` counts the
    records with no messages: the episode raised an error, and it is graded as a failure, as the Halo eval counts
    it."""

    grades: list[Grade]
    generation_errors: int
    raised_episodes: int


def grade_trajectory_records(
    records: Iterable[Mapping[str, Any]], tasks_by_id: Mapping[str, Task]
) -> TrajectoryGrades:
    """Grade each episode record. A record whose id is in no task raises ``ValueError``."""
    grades = []
    generation_errors = 0
    raised_episodes = 0
    for record in records:
        if record.get("type") != _EPISODE_RECORD:
            continue
        if record.get("generation_error"):
            generation_errors += 1
            continue
        if record.get("id") not in tasks_by_id:
            raise ValueError(f"the episode id {record.get('id')!r} is not in the dataset")
        raised_episodes += "messages" not in record
        info = record.get("info") or {}
        final_answer = info.get("final_response") if info.get("completed") else None
        episode = episode_from_messages(record.get("messages") or (), final_answer)
        grades.append(grade_episode(tasks_by_id[record["id"]], episode))
    return TrajectoryGrades(grades, generation_errors, raised_episodes)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grade a Halo eval trajectory file with the practice-world grader.")
    parser.add_argument("--trajectories", required=True, type=Path, help="The JSONL file of the eval trajectories.")
    parser.add_argument("--dataset", required=True, type=Path, help="The JSONL dataset that the eval ran on.")
    args = parser.parse_args(argv)
    tasks_by_id = {row["id"]: row_to_task(row) for row in read_jsonl(args.dataset)}
    graded = grade_trajectory_records(read_jsonl(args.trajectories), tasks_by_id)
    summary = {
        **aggregate(graded.grades).to_dict(),
        "generation_errors": graded.generation_errors,
        "raised_episodes": graded.raised_episodes,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
