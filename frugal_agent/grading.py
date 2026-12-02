"""The episode grader: answer extraction and matching, tool cost, and whether a tool output supports the answer."""

import re
from dataclasses import asdict, dataclass
from typing import Any

from frugal_agent.catalog import ANSWER_MARKER
from frugal_agent.tasks import Task
from frugal_agent.tools import ToolCall, run_tool

# A value no field can hold. A call supports the answer when its output changes with the value at the target.
_COUNTERFACTUAL_VALUE = "<another value>"
# Markdown marks and quotes that can wrap the value.
_MARKUP = "*_`\"'"
_ANSWER_LINE = re.compile(
    rf"^[\s*_`>#-]*{re.escape(ANSWER_MARKER.rstrip(':'))}[\s*_`]*:(.*)$", re.IGNORECASE | re.MULTILINE
)


@dataclass(frozen=True)
class Episode:
    """What an agent did: its tool calls in order and its final reply. ``final_answer`` is ``None`` when the agent gave
    no final reply."""

    calls: tuple[ToolCall, ...]
    final_answer: str | None


@dataclass(frozen=True)
class Grade:
    """``supported`` is true when one valid call returned an output that depends on the answer."""

    success: bool
    answered: bool
    supported: bool
    tool_calls: int
    tool_cost: int
    oracle_cost: int
    difficulty: int
    default_tag: str

    @property
    def cost_ratio(self) -> float:
        return self.tool_cost / self.oracle_cost

    @property
    def unsupported_answer(self) -> bool:
        return self.answered and not self.supported

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Grade":
        return cls(**data)


def extract_answer(reply: str) -> str:
    """The text after the last answer marker that starts a line. A reply with no marker is the answer as a whole."""
    marked = _ANSWER_LINE.findall(reply)
    return marked[-1] if marked else reply


def _strip_markup(text: str) -> str:
    return text.strip().strip(_MARKUP).strip()


def normalize_answer(value: str) -> str:
    """Remove the wrapping markup and space and one final period, then fold the case."""
    text = _strip_markup(value)
    if text.endswith("."):
        text = text[:-1]
    return _strip_markup(text).casefold()


def is_correct(reply: str, expected: str) -> bool:
    """Exact match of the normalized answer. A reply that holds more than the value is wrong."""
    return normalize_answer(extract_answer(reply)) == normalize_answer(expected)


def supports_answer(task: Task, call: ToolCall) -> bool:
    """True when ``call`` is valid and its output is different in a world with another value at the target."""
    result = run_tool(task.world, call)
    if not result.valid:
        return False
    counterfactual = task.world.with_value(task.target, _COUNTERFACTUAL_VALUE)
    return result.output != run_tool(counterfactual, call).output


def grade_episode(task: Task, episode: Episode) -> Grade:
    answered = episode.final_answer is not None and bool(episode.final_answer.strip())
    return Grade(
        success=answered and is_correct(episode.final_answer, task.answer),
        answered=answered,
        supported=any(supports_answer(task, call) for call in episode.calls),
        tool_calls=len(episode.calls),
        tool_cost=sum(run_tool(task.world, call).cost for call in episode.calls),
        oracle_cost=task.oracle_cost,
        difficulty=task.difficulty,
        default_tag=task.default_tag,
    )
