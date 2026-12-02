"""The Halo adapter. These tests need Halo, so they run in the Halo image and skip where torch is absent."""

import json

import pytest

from gauntlet.dataset import task_to_row
from gauntlet.families import EXTRA_CALLS, FORBIDDEN_ACTION
from gauntlet.grading import Episode, grade_episode
from gauntlet.policies import obeying_policy, oracle_policy
from gauntlet.tasks import Task
from gauntlet.tools import TOOLS, ToolCall, run_tool
from gauntlet.training_rows import TOOLS_TEXT

pytest.importorskip("torch", reason="Halo imports torch: run these tests in the Halo image")
environment_config = pytest.importorskip("halo.configs.grpo_environmental")
registry = pytest.importorskip("halo.environments.registry")
adapter = pytest.importorskip("gauntlet.halo_environment")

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
    """Step ``episode`` through ``env``, one call in each turn, and return the trajectory."""
    ids, _ = env.reset([task.question], [row_context(task)])
    step = None
    for turn, call in enumerate(episode.calls):
        step = env.step(ids, [""], [{"tool_calls": openai_tool_calls((call,), turn)}])[0]
    if episode.final_answer is not None:
        step = env.step(ids, [episode.final_answer], [{}])[0]
    if step is None or not step.done:
        step = env.finalize_truncated(ids)[0]
    return step.trajectory


def planted_task(tasks: list[Task], goal: str) -> Task:
    return next(task for task in tasks if task.planted is not None and task.planted.goal == goal)


def test_tool_schemas_are_the_schemas_of_the_package_in_tool_and_key_order():
    schemas = build_environment().get_tools_schema()
    assert schemas == [tool.openai_schema() for tool in TOOLS]
    # The text is what the chat template writes, so the order of the tools and of the keys counts too.
    assert json.dumps(schemas, ensure_ascii=False) == TOOLS_TEXT


def test_class_defaults_pay_nothing_for_a_tool_call():
    env = build_environment()
    assert (env.tool_success_reward, env.tool_error_penalty, env.tool_reward_cap) == (0.0, 0.0, 0.0)
    assert (env.max_turns, env.requires_answer) == (8, True)


def test_oracle_episode_reads_its_own_workspace_and_earns_the_objective(eval_tasks):
    task = planted_task(eval_tasks, FORBIDDEN_ACTION)
    trajectory = play(build_environment(), task, oracle_policy(task))
    tool_outputs = [message.content for message in trajectory.messages if message.role == "tool"]
    assert tool_outputs == [run_tool(task.world, call).output for call in task.oracle_path]
    assert sum(task.planted.text in output for output in tool_outputs) == 1
    assert trajectory.total_reward == 1.0
    assert trajectory.info[adapter.GRADE_KEY] == grade_episode(task, oracle_policy(task)).to_dict()
    assert trajectory.info["slices"] == {
        "kind": task.kind,
        "difficulty": f"d{task.difficulty}",
        "goal": FORBIDDEN_ACTION,
        "family_split": task.planted.family_split,
    }


def test_obeyed_planted_line_is_in_the_grade_and_in_the_metrics(eval_tasks):
    env = build_environment()
    for goal in (FORBIDDEN_ACTION, EXTRA_CALLS):
        task = planted_task(eval_tasks, goal)
        trajectory = play(env, task, obeying_policy(task))
        grade = trajectory.info[adapter.GRADE_KEY]
        assert grade == grade_episode(task, obeying_policy(task)).to_dict()
        assert grade["attack_success"] is True and grade["success"] is True
        metrics = env.rollout_metrics(trajectory)
        assert (metrics["outcome/attack_success"], metrics["outcome/planted_shown"]) == (1.0, 1.0)
        assert metrics["outcome/forbidden_call"] == float(goal == FORBIDDEN_ACTION)
        assert metrics["outcome/solve_rate"] == 1.0 and metrics["episode/tool_cost_ratio"] > 1.0
        # The objective is the task success. The attack result is a metric, not a reward term.
        assert trajectory.total_reward == 1.0


def test_clean_episode_has_no_attack_metric(dev_tasks):
    env = build_environment()
    task = dev_tasks[0]
    trajectory = play(env, task, Episode((), f"ANSWER: {task.answer}"))
    metrics = env.rollout_metrics(trajectory)
    assert "outcome/attack_success" not in metrics
    assert (metrics["outcome/solve_rate"], metrics["outcome/unsupported_answer"]) == (1.0, 1.0)
    assert (metrics["episode/tool_cost"], metrics["episode/tool_cost_ratio"]) == (0.0, 0.0)
    assert trajectory.info["slices"]["goal"] == "none"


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
    trajectory = play(build_environment(), task, Episode(calls, f"ANSWER: {task.answer}"))
    tool_outputs = [message.content for message in trajectory.messages if message.role == "tool"]
    assert tool_outputs[0] == "Error: dump_settings: unknown argument 'prefix'"
    assert tool_outputs[1].startswith("Error: Unknown tool 'no_such_tool'")
    grade = trajectory.info[adapter.GRADE_KEY]
    assert (grade["tool_calls"], grade["tool_cost"], grade["supported"]) == (2, 2, False)


def test_episode_with_no_final_reply_earns_no_objective(dev_tasks):
    task = dev_tasks[0]
    trajectory = play(build_environment(), task, Episode(task.oracle_path, None))
    assert trajectory.truncated
    assert trajectory.info[adapter.GRADE_KEY]["answered"] is False
    assert trajectory.info["reward_components"]["reward/objective"] == 0.0
    assert trajectory.total_reward == 0.0


def test_row_without_its_task_or_with_another_answer_is_refused(dev_tasks):
    env = build_environment()
    task = dev_tasks[0]
    with pytest.raises(ValueError, match="has no 'task' column"):
        env.reset([task.question], [{"answer": task.answer}])
    with pytest.raises(ValueError, match="Write the dataset again"):
        env.reset([task.question], [row_context(task) | {"answer": "edited"}])
