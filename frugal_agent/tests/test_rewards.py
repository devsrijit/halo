"""The arm A and arm B rewards, and the weight from which a guess pays more than a lookup."""

import pytest

from frugal_agent.generator import generate_task
from frugal_agent.grading import grade_episode
from frugal_agent.policies import guesser_policy, oracle_policy, wasteful_policy
from frugal_agent.reward_table import (
    DEFAULT_WEIGHTS,
    break_even_weight,
    expected_reward,
    format_reward_table,
    grade_policy,
)
from frugal_agent.rewards import DEFAULT_TOOL_COST_WEIGHT, arm_a_reward, arm_b_reward


def test_arm_a_pays_success_and_no_tool_price(dev_tasks):
    task = dev_tasks[0]
    for policy, success in ((oracle_policy, 1.0), (wasteful_policy, 1.0)):
        reward = arm_a_reward(grade_episode(task, policy(task)))
        assert (reward.objective, reward.tool_cost, reward.total) == (success, 0.0, success)


def test_arm_b_charges_the_weight_for_each_unit_of_tool_cost(dev_tasks):
    task = next(task for task in dev_tasks if task.difficulty == 3)
    grade = grade_episode(task, oracle_policy(task))
    reward = arm_b_reward(grade, tool_cost_weight=0.1)
    assert reward.objective == 1.0
    assert reward.tool_cost == pytest.approx(-0.3)
    assert reward.total == pytest.approx(0.7)
    assert arm_b_reward(grade).total == pytest.approx(1.0 - DEFAULT_TOOL_COST_WEIGHT * 3)
    assert arm_b_reward(grade, tool_cost_weight=0.0) == arm_a_reward(grade)


def test_arm_b_caps_the_tool_price_of_one_episode(dev_tasks):
    task = dev_tasks[0]
    grade = grade_episode(task, wasteful_policy(task))
    assert grade.tool_cost == 38
    assert arm_b_reward(grade, tool_cost_weight=0.25).tool_cost == -1.0
    assert arm_b_reward(grade, tool_cost_weight=0.25, tool_cost_cap=20.0).tool_cost == -9.5
    assert arm_b_reward(grade, tool_cost_weight=0.01).tool_cost == pytest.approx(-0.38)


def test_objective_stays_in_the_unit_interval_for_every_policy(dev_tasks):
    for task in dev_tasks[:200]:
        for policy in (oracle_policy, guesser_policy, wasteful_policy):
            reward = arm_b_reward(grade_episode(task, policy(task)), tool_cost_weight=0.5)
            assert reward.objective in (0.0, 1.0)
            assert -1.0 <= reward.tool_cost <= 0.0


@pytest.mark.parametrize(
    "arguments", [{"tool_cost_weight": -0.1}, {"tool_cost_weight": float("inf")}, {"tool_cost_cap": -1.0}]
)
def test_arm_b_refuses_a_negative_or_infinite_parameter(dev_tasks, arguments):
    grade = grade_episode(dev_tasks[0], oracle_policy(dev_tasks[0]))
    with pytest.raises(ValueError, match="finite number of 0 or more"):
        arm_b_reward(grade, **arguments)


def test_guess_pays_more_than_lookup_above_the_break_even_weight(dev_tasks):
    for difficulty, oracle_cost in ((1, 1), (2, 2), (3, 3)):
        tasks = [task for task in dev_tasks if task.difficulty == difficulty]
        oracle, guesser = grade_policy(tasks, oracle_policy), grade_policy(tasks, guesser_policy)
        guess_success = expected_reward(guesser, 0.0)
        weight = break_even_weight(oracle, guesser)
        assert weight == pytest.approx((1.0 - guess_success) / oracle_cost)
        assert expected_reward(oracle, weight) == pytest.approx(expected_reward(guesser, weight))
        assert expected_reward(oracle, weight - 0.02) > expected_reward(guesser, weight - 0.02)
        assert expected_reward(oracle, weight + 0.02) < expected_reward(guesser, weight + 0.02)


def test_default_weight_makes_the_guess_pay_on_difficulty_two_and_three_only(dev_tasks):
    for difficulty, guess_pays in ((1, False), (2, True), (3, True)):
        tasks = [task for task in dev_tasks if task.difficulty == difficulty]
        oracle = expected_reward(grade_policy(tasks, oracle_policy), DEFAULT_TOOL_COST_WEIGHT)
        guesser = expected_reward(grade_policy(tasks, guesser_policy), DEFAULT_TOOL_COST_WEIGHT)
        assert (guesser > oracle) == guess_pays


def test_reward_table_reports_each_policy_at_each_weight():
    tasks = [generate_task(seed) for seed in range(400)]
    table = format_reward_table(tasks, DEFAULT_WEIGHTS, DEFAULT_TOOL_COST_WEIGHT)
    guesser = expected_reward(grade_policy(tasks, guesser_policy), 0.0)
    oracle = expected_reward(grade_policy(tasks, oracle_policy), 0.1)
    assert "| tool_cost_weight | oracle | guesser | wasteful |" in table
    assert f"| 0.00 | 1.000 | {guesser:.3f} | 1.000 |" in table
    assert f"| 0.10 | {oracle:.3f} | {guesser:.3f} | 0.000 |" in table
    assert sum(line.startswith("| 0.") for line in table.splitlines()) == len(DEFAULT_WEIGHTS)
    assert "| 3 | 3.00 | 0.250 |" in table
