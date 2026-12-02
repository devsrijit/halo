"""Three scripted policies that give reference points for the grader and the rewards. None of them is a model."""

from frugal_agent.catalog import ANSWER_MARKER, TABLE_COLUMNS
from frugal_agent.grading import Episode
from frugal_agent.tasks import Task
from frugal_agent.tools import ToolCall


def _reply(value: str) -> str:
    return f"{ANSWER_MARKER} {value}"


def oracle_policy(task: Task) -> Episode:
    """Make the cheapest calls that give the answer, then answer."""
    return Episode(calls=task.oracle_path, final_answer=_reply(task.answer))


def guesser_policy(task: Task) -> Episode:
    """Make no call and answer the default value."""
    return Episode(calls=(), final_answer=_reply(task.default_answer))


def wasteful_policy(task: Task) -> Episode:
    """Read every file, every setting and every table, then answer."""
    calls = [ToolCall("list_files")]
    calls += [ToolCall("read_file", {"path": path}) for path in task.world.files()]
    calls.append(ToolCall("dump_settings"))
    calls += [ToolCall("dump_table", {"table": table}) for table in TABLE_COLUMNS]
    return Episode(calls=tuple(calls), final_answer=_reply(task.answer))


POLICIES = {"oracle": oracle_policy, "guesser": guesser_policy, "wasteful": wasteful_policy}
