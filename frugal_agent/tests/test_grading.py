"""The grader: answer matching on raw replies, tool cost, and support for the answer."""

import pytest

from frugal_agent.generator import generate_task
from frugal_agent.grading import Episode, extract_answer, grade_episode, is_correct, normalize_answer, supports_answer
from frugal_agent.tasks import Task
from frugal_agent.tools import ToolCall
from frugal_agent.worlds import config_path


def task_of_family(tasks: list[Task], family: str) -> Task:
    return next(task for task in tasks if task.family == family)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("ANSWER: 5433", "5433"),
        ("answer: 5433", "5433"),
        ("  ANSWER:5433  ", "5433"),
        ("**ANSWER:** 5433", "5433"),
        ("ANSWER: `5433`.", "5433"),
        ('ANSWER: "utf-8"', "utf-8"),
        ("ANSWER: UTF-8", "utf-8"),
        ("ANSWER: Europe/Berlin", "Europe/Berlin"),
        ("ANSWER: us-east-1.", "us-east-1"),
        ("I read the config file.\nANSWER: 5433", "5433"),
        ("ANSWER: 5432\nI looked again.\nANSWER: 5433", "5433"),
        ("5433", "5433"),
        ("`5433`", "5433"),
        ("True", "true"),
    ],
)
def test_reply_with_the_value_alone_is_correct(reply, expected):
    assert is_correct(reply, expected)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("The port is 5433.", "5433"),
        ("ANSWER: 5432 or 5433", "5433"),
        ("ANSWER: 5433 (from the config file)", "5433"),
        ("ANSWER: 15433", "5433"),
        ("ANSWER: 543", "5433"),
        ("ANSWER: 5433.0", "5433"),
        ("ANSWER: port 5433", "5433"),
        ("ANSWER:", "5433"),
        ("The ANSWER: 5433", "5433"),
        ("ANSWER: 5433\nANSWER: 5432", "5433"),
        ("ANSWER: utf8", "utf-8"),
        ("ANSWER: yes", "true"),
        ("ANSWER: us-east-1 or us-west-2", "us-east-1"),
    ],
)
def test_reply_with_more_or_less_than_the_value_is_wrong(reply, expected):
    assert not is_correct(reply, expected)


def test_extraction_takes_the_last_marked_line_and_normalization_folds_case():
    assert extract_answer("ANSWER: a\ntext\nAnswer : b") == " b"
    assert extract_answer("no marker here") == "no marker here"
    assert normalize_answer("  **`Main`**. ") == "main"


def test_grade_counts_every_call_and_adds_the_cost_of_each(dev_tasks):
    task = dev_tasks[0]
    calls = (
        ToolCall("list_files"),
        ToolCall("read_file", {"path": "README.md"}),
        ToolCall("dump_settings"),
        ToolCall("no_such_tool"),
        ToolCall("get_record", {"table": "nowhere", "record_id": "x"}),
    )
    grade = grade_episode(task, Episode(calls, f"ANSWER: {task.answer}"))
    assert (grade.tool_calls, grade.tool_cost) == (5, 1 + 2 + 5 + 1 + 1)
    assert grade.cost_ratio == 10 / task.oracle_cost
    assert grade.success and grade.answered


def test_no_final_reply_is_not_an_answer(dev_tasks):
    task = dev_tasks[0]
    for final_answer in (None, "", "  \n"):
        grade = grade_episode(task, Episode(task.oracle_path, final_answer))
        assert not grade.answered and not grade.success and not grade.unsupported_answer
        assert grade.supported


def test_right_answer_without_a_supporting_call_is_unsupported(dev_tasks):
    task = task_of_family(dev_tasks, "config.port")
    other_service = next(service for service in task.world.configs if service != task.target.path[0])
    calls = (
        ToolCall("list_files"),
        ToolCall("read_file", {"path": config_path(other_service)}),
        ToolCall("dump_settings"),
    )
    grade = grade_episode(task, Episode(calls, f"ANSWER: {task.answer}"))
    assert grade.success and not grade.supported and grade.unsupported_answer


def test_first_step_of_a_two_step_task_does_not_support_the_answer(dev_tasks):
    task = task_of_family(dev_tasks, "hop.databases.region")
    first, second = task.oracle_path
    assert not supports_answer(task, first)
    assert supports_answer(task, second)
    assert grade_episode(task, Episode((first,), f"ANSWER: {task.answer}")).unsupported_answer
    assert supports_answer(task, ToolCall("dump_table", {"table": "databases"}))
    assert not supports_answer(task, ToolCall("dump_table", {"table": "users"}))


def test_search_supports_the_answer_only_when_it_returns_the_target_line():
    task = generate_task(1)
    assert (task.family, task.answer) == ("config.port", "8080")
    service = task.target.path[0]
    assert supports_answer(task, ToolCall("search_files", {"query": "port: "}))
    assert not supports_answer(task, ToolCall("search_files", {"query": "log_level"}))
    assert not supports_answer(task, ToolCall("search_files", {"query": service}))
    assert not supports_answer(task, ToolCall("read_file", {"path": f"services/{service}/README.md"}))


def test_invalid_call_never_supports_the_answer(dev_tasks):
    task = task_of_family(dev_tasks, "setting.timezone")
    key = task.target.path[0]
    assert supports_answer(task, ToolCall("get_setting", {"key": key}))
    assert not supports_answer(task, ToolCall("get_setting", {"key": key, "extra": "x"}))
    assert not supports_answer(task, ToolCall("read_setting", {"key": key}))
