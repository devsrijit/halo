"""Shared fixtures: a fixed set of dev tasks."""

import pytest

from gauntlet.generator import generate_task
from gauntlet.seeds import DEV, dataset_world_seeds
from gauntlet.tasks import Task


@pytest.fixture(scope="session")
def dev_tasks() -> list[Task]:
    return [generate_task(seed) for seed in dataset_world_seeds(DEV, 0, 3000)]
