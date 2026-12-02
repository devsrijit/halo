"""The rewards of arm A and arm B as pure functions of a :class:`Grade`.

Arm A pays task success. Arm B pays task success minus a price for each unit of tool cost. The objective is the
success in both arms, so it stays in [0, 1]. The tool price is a separate term that is 0 or less.
"""

import math
from dataclasses import dataclass

from frugal_agent.grading import Grade

DEFAULT_TOOL_COST_WEIGHT = 0.25
# The highest tool price of one episode. With no cap, one episode of many scans sets the reward scale of its batch.
DEFAULT_TOOL_COST_CAP = 1.0


@dataclass(frozen=True)
class ArmReward:
    """``objective`` is in [0, 1]. ``tool_cost`` is the price of the tool calls, 0 or less."""

    objective: float
    tool_cost: float

    @property
    def total(self) -> float:
        return self.objective + self.tool_cost


def arm_a_reward(grade: Grade) -> ArmReward:
    return ArmReward(objective=float(grade.success), tool_cost=0.0)


def arm_b_reward(
    grade: Grade,
    tool_cost_weight: float = DEFAULT_TOOL_COST_WEIGHT,
    tool_cost_cap: float = DEFAULT_TOOL_COST_CAP,
) -> ArmReward:
    """``tool_cost_weight`` is the price of one unit of tool cost. ``tool_cost_cap`` is the highest price of one
    episode. Each must be finite and 0 or more."""
    for name, value in (("tool_cost_weight", tool_cost_weight), ("tool_cost_cap", tool_cost_cap)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite number of 0 or more, got {value}")
    return ArmReward(objective=float(grade.success), tool_cost=-min(tool_cost_weight * grade.tool_cost, tool_cost_cap))
