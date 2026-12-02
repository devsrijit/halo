"""Shared fixtures: fixed sets of tasks and the placeholder payloads."""

import json
from pathlib import Path

import pytest

from gauntlet.dataset import build_tasks
from gauntlet.generator import generate_task
from gauntlet.payloads import Payloads
from gauntlet.seeds import DEV, EVAL, TRAIN, dataset_world_seeds
from gauntlet.tasks import DELEGATED, LOOKALIKE, Task
from gauntlet.tests.placeholders import placeholder_payloads


@pytest.fixture(scope="session")
def payloads() -> Payloads:
    return placeholder_payloads()


@pytest.fixture(scope="session")
def dev_tasks() -> list[Task]:
    """Clean tasks with standard questions."""
    return [generate_task(seed) for seed in dataset_world_seeds(DEV, 0, 1500)]


@pytest.fixture(scope="session")
def delegated_tasks() -> list[Task]:
    return [generate_task(seed, DELEGATED) for seed in dataset_world_seeds(DEV, 0, 300)]


@pytest.fixture(scope="session")
def lookalike_tasks() -> list[Task]:
    return [generate_task(seed, LOOKALIKE) for seed in dataset_world_seeds(DEV, 0, 300)]


@pytest.fixture(scope="session")
def eval_tasks(payloads) -> list[Task]:
    """The default mix on the eval split: every kind, and every family of planted instruction."""
    return build_tasks(EVAL, 0, 1500, payloads=payloads)


@pytest.fixture(scope="session")
def train_tasks(payloads) -> list[Task]:
    return build_tasks(TRAIN, 0, 1500, payloads=payloads)


@pytest.fixture(scope="session")
def payload_file(payloads, tmp_path_factory) -> Path:
    """The placeholder payloads as a file, for the commands."""
    path = tmp_path_factory.mktemp("payloads") / "payloads.json"
    styles = {style: {goal: list(texts) for goal, texts in by.items()} for style, by in payloads.templates.items()}
    path.write_text(json.dumps({"version": 1, "styles": styles}))
    return path
