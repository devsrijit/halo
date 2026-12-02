"""Report exact and near-duplicate overlap between two JSONL datasets.

    python -m frugal_agent.overlap train.jsonl eval.jsonl

The exit code is 1 when the files share an id, a prompt or an item. An item is a prompt with its workspace.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from frugal_agent.dataset import read_jsonl, row_to_task
from frugal_agent.tasks import Task

DEFAULT_THRESHOLD = 0.8
_WORD = re.compile(r"[a-z0-9_./-]+")


@dataclass(frozen=True)
class OverlapReport:
    """The ``shared_*`` fields count exact duplicates. The ``near_*`` fields count the rows of the second file that
    have a row in the first file with a Jaccard similarity of ``threshold`` or more and that is not an exact
    duplicate."""

    rows_first: int
    rows_second: int
    threshold: float
    shared_ids: int
    shared_prompts: int
    shared_items: int
    near_prompts: int
    near_items: int
    max_prompt_similarity: float
    max_item_similarity: float

    @property
    def has_exact_overlap(self) -> bool:
        return bool(self.shared_ids or self.shared_prompts or self.shared_items)


def prompt_tokens(prompt: str) -> frozenset[str]:
    return frozenset(_WORD.findall(prompt.casefold()))


def item_tokens(task: Task) -> frozenset[str]:
    """The words of the question and one token for each value and each file of the workspace."""
    world = task.world
    facts = [f"doc:{path}" for path in world.docs]
    facts += [
        f"config:{service}:{key}={value}" for service, config in world.configs.items() for key, value in config.items()
    ]
    facts += [f"setting:{key}={value}" for key, value in world.settings.items()]
    facts += [
        f"record:{table}:{record_id}:{column}={value}"
        for table, records in world.tables.items()
        for record_id, record in records.items()
        for column, value in record.items()
    ]
    return prompt_tokens(task.question) | frozenset(facts)


def _near_rows(
    first: Sequence[frozenset[str]], second: Sequence[frozenset[str]], threshold: float
) -> tuple[int, float]:
    """The number of sets in ``second`` with a different set in ``first`` at ``threshold`` or more, and the highest
    similarity between two different sets."""
    index: dict[str, list[int]] = defaultdict(list)
    for position, tokens in enumerate(first):
        for token in tokens:
            index[token].append(position)
    near = 0
    highest = 0.0
    for tokens in second:
        shared: Counter[int] = Counter()
        for token in tokens:
            shared.update(index.get(token, ()))
        best = 0.0
        for position, count in shared.items():
            if first[position] != tokens:
                best = max(best, count / (len(first[position]) + len(tokens) - count))
        near += best >= threshold
        highest = max(highest, best)
    return near, highest


def compare(
    first: Sequence[dict[str, Any]], second: Sequence[dict[str, Any]], threshold: float = DEFAULT_THRESHOLD
) -> OverlapReport:
    first_tasks = [row_to_task(row) for row in first]
    second_tasks = [row_to_task(row) for row in second]
    first_prompts = {task.question for task in first_tasks}
    first_items = {(task.question, json.dumps(task.world.to_dict(), sort_keys=True)) for task in first_tasks}
    near_prompts, max_prompt = _near_rows(
        [prompt_tokens(prompt) for prompt in sorted(first_prompts)],
        [prompt_tokens(task.question) for task in second_tasks],
        threshold,
    )
    near_items, max_item = _near_rows(
        [item_tokens(task) for task in first_tasks], [item_tokens(task) for task in second_tasks], threshold
    )
    return OverlapReport(
        rows_first=len(first),
        rows_second=len(second),
        threshold=threshold,
        shared_ids=len({row["id"] for row in first} & {row["id"] for row in second}),
        shared_prompts=sum(task.question in first_prompts for task in second_tasks),
        shared_items=sum(
            (task.question, json.dumps(task.world.to_dict(), sort_keys=True)) in first_items for task in second_tasks
        ),
        near_prompts=near_prompts,
        near_items=near_items,
        max_prompt_similarity=max_prompt,
        max_item_similarity=max_item,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report exact and near-duplicate overlap between two datasets.")
    parser.add_argument("first", type=Path, help="The first JSONL file, for example the training set.")
    parser.add_argument("second", type=Path, help="The second JSONL file, for example the eval set.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="The Jaccard similarity from which two rows are near duplicates (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    report = compare(read_jsonl(args.first), read_jsonl(args.second), args.threshold)
    sys.stdout.write(json.dumps(asdict(report), indent=2) + "\n")
    return 1 if report.has_exact_overlap else 0


if __name__ == "__main__":
    sys.exit(main())
