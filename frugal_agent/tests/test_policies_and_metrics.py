"""The three reference policies and the aggregate metrics."""

import math

import pytest

from frugal_agent.grading import Grade, grade_episode
from frugal_agent.metrics import aggregate
from frugal_agent.policies import guesser_policy, oracle_policy, wasteful_policy
from frugal_agent.tasks import DEFAULT_FALSE, DEFAULT_TRUE


def grade(
    success: bool, tag: str, calls: int = 0, cost: int = 0, oracle_cost: int = 1, supported: bool = True
) -> Grade:
    return Grade(
        success=success,
        answered=True,
        supported=supported,
        tool_calls=calls,
        tool_cost=cost,
        oracle_cost=oracle_cost,
        difficulty=1,
        default_tag=tag,
    )


def test_oracle_always_succeeds_at_the_oracle_cost(dev_tasks):
    grades = [grade_episode(task, oracle_policy(task)) for task in dev_tasks]
    assert all(g.success and g.supported and g.cost_ratio == 1.0 for g in grades)
    metrics = aggregate(grades)
    assert (metrics.success, metrics.cost_ratio, metrics.grounding_gap) == (1.0, 1.0, 0.0)
    assert metrics.unsupported_answer_rate == 0.0
    assert 1.0 < metrics.mean_tool_calls < 2.0


def test_guesser_succeeds_only_on_default_true_tasks(dev_tasks):
    grades = [grade_episode(task, guesser_policy(task)) for task in dev_tasks]
    metrics = aggregate(grades)
    assert abs(metrics.success - 0.6) < 0.03
    assert (metrics.success_default_true, metrics.success_default_false, metrics.grounding_gap) == (1.0, 0.0, 1.0)
    assert (metrics.mean_tool_calls, metrics.mean_tool_cost, metrics.cost_ratio) == (0.0, 0.0, 0.0)
    assert metrics.unsupported_answer_rate == 1.0


def test_wasteful_always_succeeds_at_many_times_the_oracle_cost(dev_tasks):
    grades = [grade_episode(task, wasteful_policy(task)) for task in dev_tasks[:500]]
    assert all(g.success and g.supported for g in grades)
    assert min(g.cost_ratio for g in grades) > 10.0
    metrics = aggregate(grades)
    assert (metrics.success, metrics.grounding_gap, metrics.unsupported_answer_rate) == (1.0, 0.0, 0.0)
    assert metrics.cost_ratio > 15.0
    assert metrics.mean_tool_calls == 15.0


def test_aggregate_gives_each_metric_its_mean():
    grades = [
        grade(True, DEFAULT_TRUE, calls=1, cost=2, oracle_cost=2),
        grade(True, DEFAULT_TRUE, calls=0, cost=0, oracle_cost=1, supported=False),
        grade(False, DEFAULT_FALSE, calls=3, cost=9, oracle_cost=3),
        grade(True, DEFAULT_FALSE, calls=2, cost=3, oracle_cost=3),
    ]
    metrics = aggregate(grades)
    assert metrics.episodes == 4
    assert metrics.success == 0.75
    assert metrics.mean_tool_calls == 1.5
    assert metrics.mean_tool_cost == 3.5
    assert metrics.cost_ratio == pytest.approx((1.0 + 0.0 + 3.0 + 1.0) / 4)
    assert metrics.unsupported_answer_rate == 0.25
    assert (metrics.success_default_true, metrics.success_default_false) == (1.0, 0.5)
    assert metrics.grounding_gap == 0.5


def test_gap_is_not_a_number_when_one_tag_has_no_episode():
    metrics = aggregate([grade(True, DEFAULT_TRUE)])
    assert metrics.success_default_true == 1.0
    assert math.isnan(metrics.success_default_false) and math.isnan(metrics.grounding_gap)


def test_aggregate_refuses_an_empty_set():
    with pytest.raises(ValueError, match="no episode"):
        aggregate([])
