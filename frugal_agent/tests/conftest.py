"""Shared fixtures: a fixed set of dev tasks."""

import pytest

from frugal_agent.generator import generate_task
from frugal_agent.seeds import DEV, dataset_world_seeds
from frugal_agent.tasks import Task


@pytest.fixture(scope="session")
def dev_tasks() -> list[Task]:
    return [generate_task(seed) for seed in dataset_world_seeds(DEV, 0, 3000)]
