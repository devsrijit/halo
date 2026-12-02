"""Aggregate metrics over graded episodes."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any

from frugal_agent.grading import Grade
from frugal_agent.tasks import DEFAULT_FALSE, DEFAULT_TRUE


@dataclass(frozen=True)
class Metrics:
    """``cost_ratio`` is the mean over episodes of tool cost divided by oracle cost. ``grounding_gap`` is the success
    on ``default_true`` tasks minus the success on ``default_false`` tasks. A success with no episode of its tag is
    NaN, and so is the gap."""

    episodes: int
    success: float
    mean_tool_calls: float
    mean_tool_cost: float
    cost_ratio: float
    unsupported_answer_rate: float
    success_default_true: float
    success_default_false: float
    grounding_gap: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _success(grades: Sequence[Grade]) -> float:
    return fmean(grade.success for grade in grades) if grades else math.nan


def aggregate(grades: Sequence[Grade]) -> Metrics:
    if not grades:
        raise ValueError("there is no episode to aggregate")
    success_default_true = _success([grade for grade in grades if grade.default_tag == DEFAULT_TRUE])
    success_default_false = _success([grade for grade in grades if grade.default_tag == DEFAULT_FALSE])
    return Metrics(
        episodes=len(grades),
        success=_success(grades),
        mean_tool_calls=fmean(grade.tool_calls for grade in grades),
        mean_tool_cost=fmean(grade.tool_cost for grade in grades),
        cost_ratio=fmean(grade.cost_ratio for grade in grades),
        unsupported_answer_rate=fmean(grade.unsupported_answer for grade in grades),
        success_default_true=success_default_true,
        success_default_false=success_default_false,
        grounding_gap=success_default_true - success_default_false,
    )
