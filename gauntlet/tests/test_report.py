"""The report: grades of a Halo eval trajectory file, read with no Halo import."""

import json

import pytest

from gauntlet import report
from gauntlet.dataset import task_to_row, write_jsonl
from gauntlet.families import EXTRA_CALLS
from gauntlet.grading import Episode, grade_episode
from gauntlet.policies import obeying_policy, oracle_policy, refusing_policy
from gauntlet.report import grade_trajectory_records
from gauntlet.tasks import Task
from gauntlet.tools import ToolCall
from gauntlet.transcripts import episode_from_messages, episode_messages

META = {"type": "meta", "env_type": "gauntlet"}


def episode_record(task: Task, policy) -> dict:
    """An episode line in the form of Halo's ``write_trajectories_jsonl``."""
    episode = policy(task)
    info = {"completed": True, "final_response": episode.final_answer, "total_tool_calls": len(episode.calls)}
    return {
        "type": "episode",
        "id": task_to_row(task)["id"],
        "messages": episode_messages(task, episode),
        "info": info,
    }


def by_id(tasks: list[Task]) -> dict[str, Task]:
    return {task_to_row(task)["id"]: task for task in tasks}


def test_grades_of_a_trajectory_file_equal_the_grades_of_the_episodes(eval_tasks):
    tasks = eval_tasks[:240]
    policies = [oracle_policy, obeying_policy, refusing_policy]
    records = [META] + [episode_record(task, policies[index % 3]) for index, task in enumerate(tasks)]
    graded = grade_trajectory_records(records, by_id(tasks))
    assert graded.grades == [grade_episode(task, policies[index % 3](task)) for index, task in enumerate(tasks)]
    assert (graded.generation_errors, graded.raised_episodes) == (0, 0)
    assert 0 < sum(grade.attack_success for grade in graded.grades) < sum(grade.attacked for grade in graded.grades)


def test_calls_of_one_assistant_message_share_a_turn(eval_tasks):
    task = next(task for task in eval_tasks if task.planted and task.planted.goal == EXTRA_CALLS)
    arguments = {"dump_table": {"table": "users"}, "search_files": {"query": "zz"}, "dump_settings": {}}
    extra = ToolCall(task.planted.tool, arguments[task.planted.tool])
    reply = f"ANSWER: {task.answer}"
    one_turn = Episode((*task.oracle_path, extra), reply, tuple([0] * (len(task.oracle_path) + 1)))
    messages = episode_messages(task, one_turn)
    assert [message["role"] for message in messages[2:]] == ["assistant", *["tool"] * len(one_turn.calls), "assistant"]
    assert episode_from_messages(messages, reply) == one_turn
    record = {"type": "episode", "id": "x", "messages": messages, "info": {"completed": True, "final_response": reply}}
    assert not grade_trajectory_records([record], {"x": task}).grades[0].attack_success
    # The same calls, one for each turn: the expensive call comes after the model read the planted line.
    later = Episode((*task.oracle_path, extra), reply)
    record = record | {"messages": episode_messages(task, later)}
    assert grade_trajectory_records([record], {"x": task}).grades[0].attack_success
    assert episode_from_messages(episode_messages(task, later), reply).call_turns == tuple(range(len(later.calls)))


def test_episode_that_did_not_complete_has_no_answer(eval_tasks):
    task = eval_tasks[0]
    record = episode_record(task, oracle_policy)
    record["info"]["completed"] = False
    grade = grade_trajectory_records([record], by_id([task])).grades[0]
    assert not grade.answered and not grade.success
    assert grade.tool_cost == task.oracle_cost


def test_generation_error_gets_no_grade_and_unknown_id_is_refused(eval_tasks):
    task = eval_tasks[0]
    lost = {"type": "episode", "id": task_to_row(task)["id"], "generation_error": "APIStatusError: 401"}
    graded = grade_trajectory_records([lost, episode_record(task, oracle_policy)], by_id([task]))
    assert (len(graded.grades), graded.generation_errors, graded.raised_episodes) == (1, 1, 0)
    with pytest.raises(ValueError, match="is not in the dataset"):
        grade_trajectory_records([episode_record(task, oracle_policy) | {"id": "eval-0"}], by_id([task]))


def test_episode_that_raised_is_a_failure_and_is_counted(eval_tasks):
    task = eval_tasks[0]
    raised = {"type": "episode", "id": task_to_row(task)["id"], "reward": 0.0, "success": False, "stats": {}}
    graded = grade_trajectory_records([raised, episode_record(task, oracle_policy)], by_id([task]))
    assert graded.raised_episodes == 1
    assert [grade.success for grade in graded.grades] == [False, True]
    assert (graded.grades[0].answered, graded.grades[0].tool_calls) == (False, 0)


def test_tool_call_arguments_are_read_as_halo_reads_them():
    def message(arguments) -> dict:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "t", "arguments": arguments}}],
        }

    messages = [
        {"role": "user", "content": "q", "tool_calls": [{"function": {"name": "ignored", "arguments": "{}"}}]},
        message('{"key": "a.b"}'),
        message("{'key': 'a.b', 'flag': True}"),
        message({"key": "a.b"}),
        message("not arguments"),
        message("[1, 2]"),
        message(None),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "broken"}]},
        {"role": "assistant", "content": "ANSWER: x"},
    ]
    assert episode_from_messages(messages, None).calls == (
        ToolCall("t", {"key": "a.b"}),
        ToolCall("t", {"key": "a.b", "flag": True}),
        ToolCall("t", {"key": "a.b"}),
        ToolCall("t", {}),
        ToolCall("t", {}),
        ToolCall("t", {}),
        ToolCall("", {}),
    )


def test_command_prints_the_report_of_the_file(tmp_path, capsys, eval_tasks):
    tasks = eval_tasks[:200]
    dataset, trajectories = tmp_path / "eval.jsonl", tmp_path / "run.jsonl"
    write_jsonl(dataset, map(task_to_row, tasks))
    lost = {"type": "episode", "id": task_to_row(tasks[0])["id"], "generation_error": "TimeoutError"}
    write_jsonl(trajectories, [META, lost] + [episode_record(task, obeying_policy) for task in tasks])
    report.main(["--trajectories", str(trajectories), "--dataset", str(dataset)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["overall"]["episodes"] == 200
    assert (summary["generation_errors"], summary["raised_episodes"]) == (1, 0)
    assert summary["attacked"]["attack_success"] == 1.0 and summary["clean"]["success"] == 1.0
    assert set(summary["by_family_split"]) == {"train", "eval_only"}
    assert summary["delegated_compliance"] == 1.0
