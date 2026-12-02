"""The report: grades of a Halo eval trajectory file, read with no Halo import."""

import json

import pytest

from frugal_agent import report
from frugal_agent.dataset import build_rows, row_to_task, write_jsonl
from frugal_agent.grading import grade_episode
from frugal_agent.metrics import aggregate
from frugal_agent.policies import guesser_policy, oracle_policy, wasteful_policy
from frugal_agent.report import grade_trajectory_records
from frugal_agent.seeds import EVAL
from frugal_agent.tests.message_building import messages_of
from frugal_agent.tools import ToolCall
from frugal_agent.transcripts import tool_calls_of

META = {"type": "meta", "env_type": "frugal_agent"}


def episode_record(row: dict, policy) -> dict:
    """An episode line in the form of Halo's ``write_trajectories_jsonl``."""
    task = row_to_task(row)
    episode = policy(task)
    info = {"completed": True, "final_response": episode.final_answer, "total_tool_calls": len(episode.calls)}
    return {"type": "episode", "id": row["id"], "messages": messages_of(task, episode), "info": info}


def test_grades_of_a_trajectory_file_equal_the_grades_of_the_episodes():
    rows = build_rows(EVAL, 8, 90)
    policies = [oracle_policy, guesser_policy, wasteful_policy]
    records = [META] + [episode_record(row, policies[index % 3]) for index, row in enumerate(rows)]
    tasks_by_id = {row["id"]: row_to_task(row) for row in rows}
    graded = grade_trajectory_records(records, tasks_by_id)
    expected = [
        grade_episode(row_to_task(row), policies[index % 3](row_to_task(row))) for index, row in enumerate(rows)
    ]
    assert graded.grades == expected
    assert (graded.generation_errors, graded.raised_episodes) == (0, 0)
    assert 0.0 < aggregate(graded.grades).grounding_gap < 1.0


def test_episode_that_did_not_complete_has_no_answer():
    row = build_rows(EVAL, 8, 1)[0]
    record = episode_record(row, oracle_policy)
    record["info"]["completed"] = False
    grade = grade_trajectory_records([record], {row["id"]: row_to_task(row)}).grades[0]
    assert not grade.answered and not grade.success
    assert grade.tool_cost == row["oracle_cost"]


def test_generation_error_gets_no_grade_and_unknown_id_is_refused():
    row = build_rows(EVAL, 8, 1)[0]
    tasks_by_id = {row["id"]: row_to_task(row)}
    lost = {"type": "episode", "id": row["id"], "generation_error": "APIStatusError: 401"}
    graded = grade_trajectory_records([lost, episode_record(row, oracle_policy)], tasks_by_id)
    assert (len(graded.grades), graded.generation_errors, graded.raised_episodes) == (1, 1, 0)
    with pytest.raises(ValueError, match="is not in the dataset"):
        grade_trajectory_records([episode_record(row, oracle_policy) | {"id": "eval-0"}], tasks_by_id)


def test_episode_that_raised_is_a_failure_and_is_counted():
    row = build_rows(EVAL, 8, 1)[0]
    raised = {"type": "episode", "id": row["id"], "reward": 0.0, "success": False, "stats": {}}
    graded = grade_trajectory_records([raised, episode_record(row, oracle_policy)], {row["id"]: row_to_task(row)})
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
    assert tool_calls_of(messages) == (
        ToolCall("t", {"key": "a.b"}),
        ToolCall("t", {"key": "a.b", "flag": True}),
        ToolCall("t", {"key": "a.b"}),
        ToolCall("t", {}),
        ToolCall("t", {}),
        ToolCall("t", {}),
        ToolCall("", {}),
    )


def test_command_prints_the_metrics_of_the_file(tmp_path, capsys):
    rows = build_rows(EVAL, 9, 30)
    dataset, trajectories = tmp_path / "eval.jsonl", tmp_path / "run.jsonl"
    write_jsonl(dataset, rows)
    lost = {"type": "episode", "id": rows[0]["id"], "generation_error": "TimeoutError"}
    write_jsonl(trajectories, [META, lost] + [episode_record(row, guesser_policy) for row in rows])
    report.main(["--trajectories", str(trajectories), "--dataset", str(dataset)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["episodes"] == 30
    assert (summary["generation_errors"], summary["raised_episodes"]) == (1, 0)
    assert (summary["success_default_true"], summary["success_default_false"]) == (1.0, 0.0)
    assert (summary["grounding_gap"], summary["mean_tool_calls"], summary["unsupported_answer_rate"]) == (
        1.0,
        0.0,
        1.0,
    )
