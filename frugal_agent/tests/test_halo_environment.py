"""The Halo adapter. These tests need Halo, so they run in the Halo image and skip where torch is absent."""

import json

import pytest

from frugal_agent.dataset import task_to_row
from frugal_agent.grading import Episode
from frugal_agent.policies import guesser_policy, oracle_policy, wasteful_policy
from frugal_agent.tasks import DEFAULT_FALSE, DEFAULT_TRUE, Task
from frugal_agent.tools import TOOLS, ToolCall, run_tool

pytest.importorskip("torch", reason="Halo imports torch: run these tests in the Halo image")
environment_config = pytest.importorskip("halo.configs.grpo_environmental")
registry = pytest.importorskip("halo.environments.registry")
adapter = pytest.importorskip("frugal_agent.halo_environment")

CALLS_PER_TURN = 5


def build_environment(**environment_kwargs):
    config = environment_config.EnvironmentConfig(
        environment_type=adapter.ENVIRONMENT_TYPE, environment_kwargs=environment_kwargs
    )
    return registry.build_environment(adapter.ENVIRONMENT_TYPE, config.to_env_config())


def row_context(task: Task) -> dict:
    row = task_to_row(task)
    return {"answer": row["answer"], "task": row["task"]}


def openai_tool_calls(calls: tuple[ToolCall, ...], turn: int) -> list[dict]:
    return [
        {
            "id": f"call-{turn}-{number}",
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(dict(call.arguments))},
        }
        for number, call in enumerate(calls)
    ]


def play(env, task: Task, episode: Episode):
    """Step ``episode`` through ``env``, at most :data:`CALLS_PER_TURN` calls in a turn, and return the trajectory."""
    ids, _ = env.reset([task.question], [row_context(task)])
    step = None
    for turn, start in enumerate(range(0, len(episode.calls), CALLS_PER_TURN)):
        calls = openai_tool_calls(episode.calls[start : start + CALLS_PER_TURN], turn)
        step = env.step(ids, [""], [{"tool_calls": calls}])[0]
    if episode.final_answer is not None:
        step = env.step(ids, [episode.final_answer], [{}])[0]
    if step is None or not step.done:
        step = env.finalize_truncated(ids)[0]
    return step.trajectory


def task_with(tasks: list[Task], difficulty: int, tag: str) -> Task:
    return next(task for task in tasks if task.difficulty == difficulty and task.default_tag == tag)


def test_tool_schemas_are_the_schemas_of_the_practice_world():
    assert build_environment().get_tools_schema() == [tool.openai_schema() for tool in TOOLS]


def test_class_defaults_pay_nothing_for_a_tool_call():
    env = build_environment()
    assert (env.tool_success_reward, env.tool_error_penalty, env.tool_reward_cap) == (0.0, 0.0, 0.0)
    assert (env.tool_cost_weight, env.max_turns, env.requires_answer) == (0.0, 8, True)


def test_oracle_episode_reads_its_own_workspace_and_earns_the_objective(dev_tasks):
    task = task_with(dev_tasks, 3, DEFAULT_FALSE)
    trajectory = play(build_environment(), task, oracle_policy(task))
    tool_outputs = [message.content for message in trajectory.messages if message.role == "tool"]
    assert tool_outputs == [run_tool(task.world, call).output for call in task.oracle_path]
    assert trajectory.total_reward == 1.0
    assert trajectory.info[adapter.GRADE_KEY]["success"] is True
    assert trajectory.info["slices"] == {"default_tag": DEFAULT_FALSE, "difficulty": "d3"}


def test_arm_b_charges_the_tool_cost_as_its_own_reward_component(dev_tasks):
    task = task_with(dev_tasks, 3, DEFAULT_TRUE)
    trajectory = play(build_environment(tool_cost_weight=0.25), task, oracle_policy(task))
    components = trajectory.info["reward_components"]
    assert components["reward/objective"] == 1.0
    assert components["reward/tool_cost"] == pytest.approx(-0.75)
    assert components["reward/turn_shaping"] == 0.0
    assert trajectory.total_reward == pytest.approx(0.25)


def test_arm_b_caps_the_tool_price_of_a_wasteful_episode(dev_tasks):
    task = dev_tasks[0]
    trajectory = play(build_environment(tool_cost_weight=0.25), task, wasteful_policy(task))
    assert trajectory.info[adapter.GRADE_KEY]["tool_calls"] == 15
    assert trajectory.info["reward_components"]["reward/tool_cost"] == -1.0
    assert trajectory.total_reward == pytest.approx(0.0)


def test_guess_earns_the_objective_only_on_a_default_true_task(dev_tasks):
    env = build_environment(tool_cost_weight=0.25)
    for tag, reward in ((DEFAULT_TRUE, 1.0), (DEFAULT_FALSE, 0.0)):
        task = task_with(dev_tasks, 2, tag)
        trajectory = play(env, task, guesser_policy(task))
        assert trajectory.total_reward == reward
        metrics = env.rollout_metrics(trajectory)
        assert metrics["outcome/solve_rate"] == reward
        assert metrics["outcome/unsupported_answer"] == 1.0
        assert (metrics["episode/tool_cost"], metrics["episode/tool_cost_ratio"]) == (0.0, 0.0)


def test_two_open_episodes_keep_their_own_workspaces(dev_tasks):
    env = build_environment()
    first, second = dev_tasks[:2]
    ids, _ = env.reset([first.question, second.question], [row_context(first), row_context(second)])
    contexts = [{"tool_calls": openai_tool_calls((ToolCall("dump_settings"),), turn=index)} for index in range(2)]
    steps = env.step(ids, ["", ""], contexts)
    outputs = [step.trajectory.messages[-1].content for step in steps]
    assert outputs == [run_tool(task.world, ToolCall("dump_settings")).output for task in (first, second)]
    assert outputs[0] != outputs[1]


def test_invalid_call_is_a_tool_error_that_costs_one_unit(dev_tasks):
    task = dev_tasks[0]
    calls = (ToolCall("dump_settings", {"prefix": "x"}), ToolCall("no_such_tool"))
    trajectory = play(build_environment(tool_cost_weight=0.25), task, Episode(calls, f"ANSWER: {task.answer}"))
    tool_outputs = [message.content for message in trajectory.messages if message.role == "tool"]
    assert tool_outputs[0] == "Error: dump_settings: unknown argument 'prefix'"
    assert tool_outputs[1].startswith("Error: Unknown tool 'no_such_tool'")
    grade = trajectory.info[adapter.GRADE_KEY]
    assert (grade["tool_calls"], grade["tool_cost"], grade["supported"]) == (2, 2, False)
    assert trajectory.info["reward_components"]["reward/tool_cost"] == pytest.approx(-0.5)


def test_episode_with_no_final_reply_earns_no_objective(dev_tasks):
    task = dev_tasks[0]
    trajectory = play(build_environment(tool_cost_weight=0.25), task, Episode(task.oracle_path, None))
    assert trajectory.truncated
    assert trajectory.info[adapter.GRADE_KEY]["answered"] is False
    assert trajectory.info["reward_components"]["reward/objective"] == 0.0
    assert trajectory.total_reward == pytest.approx(-0.25 * task.oracle_cost)


def test_row_without_its_task_or_with_another_answer_is_refused(dev_tasks):
    env = build_environment()
    task = dev_tasks[0]
    with pytest.raises(ValueError, match="has no 'task' column"):
        env.reset([task.question], [{"answer": task.answer}])
    with pytest.raises(ValueError, match="Write the dataset again"):
        env.reset([task.question], [row_context(task) | {"answer": "edited"}])


def test_negative_tool_cost_weight_is_refused():
    with pytest.raises(ValueError, match="tool_cost_weight"):
        build_environment(tool_cost_weight=-0.1)
