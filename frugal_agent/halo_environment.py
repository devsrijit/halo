"""The Halo adapter: the practice world as a native tool-use environment, registered as ``frugal_agent``.

Import this module before Halo resolves ``environment_type``. The dataset rows come from ``frugal_agent.generate``,
with the column ``task`` in ``context_fields``.
"""

from collections.abc import Callable
from typing import Any

from frugal_agent.catalog import SYSTEM_PROMPT
from frugal_agent.dataset import TASK_COLUMN
from frugal_agent.grading import Grade, grade_episode
from frugal_agent.rewards import DEFAULT_TOOL_COST_CAP, arm_b_reward
from frugal_agent.tasks import Task
from frugal_agent.tools import TOOLS, ToolCall, ToolSpec, run_tool
from frugal_agent.transcripts import episode_from_messages
from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import ANSWER_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolArgumentError, ToolParameter

ENVIRONMENT_TYPE = "frugal_agent"
TOOL_COST_COMPONENT = "tool_cost"
# The grade of a finished episode in ``trajectory.info``. The eval writes it into the trajectory file.
GRADE_KEY = "frugal_agent_grade"
# The task of a running episode. The leading underscore makes Halo drop it when the episode is graded.
_TASK_KEY = "_frugal_agent_task"


def _tool_handler(spec: ToolSpec) -> Callable[..., str]:
    def handle(**arguments: Any) -> str:
        trajectory = NativeToolUseEnvironment.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"the tool {spec.name} ran outside an episode, so it has no workspace")
        result = run_tool(trajectory.info[_TASK_KEY].world, ToolCall(spec.name, arguments))
        if not result.valid:
            raise ToolArgumentError(result.output)
        return result.output

    return handle


def build_tool_registry() -> NativeToolRegistry:
    """The tools of ``frugal_agent.tools`` as Halo tools. Each handler reads the workspace of the active episode."""
    registry = NativeToolRegistry()
    for spec in TOOLS:
        parameters = [
            ToolParameter(
                name=parameter.name,
                type="string",
                description=parameter.description,
                enum=list(parameter.choices) or None,
                required=parameter.required,
            )
            for parameter in spec.parameters
        ]
        registry.register(
            NativeTool(
                name=spec.name, description=spec.description, parameters=parameters, handler=_tool_handler(spec)
            )
        )
    return registry


class FrugalAgentEnvironment(NativeToolUseEnvironment):
    """One episode is one task. The objective is the task success. ``tool_cost_weight`` above 0 adds the arm B tool
    price as the shaping term ``tool_cost``; 0 gives arm A."""

    DEFAULT_MAX_TURNS = 8
    # The only tool price is the ``tool_cost`` term. Halo's own pay for each successful call would reward more calls.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True
    SHAPING_COMPONENTS = (TOOL_COST_COMPONENT,)

    def __init__(
        self,
        tool_cost_weight: float = 0.0,
        tool_cost_cap: float = DEFAULT_TOOL_COST_CAP,
        system_prompt: str | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, ge=0, tool_cost_weight=tool_cost_weight, tool_cost_cap=tool_cost_cap)
        super().__init__(tool_registry=build_tool_registry(), system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)
        self.tool_cost_weight = tool_cost_weight
        self.tool_cost_cap = tool_cost_cap

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        if GRADE_KEY in trajectory.info:
            grade = Grade.from_dict(trajectory.info[GRADE_KEY])
            metrics[SOLVE_RATE_KEY] = float(grade.success)
            metrics["outcome/unsupported_answer"] = float(grade.unsupported_answer)
            metrics["episode/tool_cost"] = float(grade.tool_cost)
            metrics["episode/tool_cost_ratio"] = grade.cost_ratio
        return metrics

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """Raises ``ValueError`` when the row has no ``task`` column or its ``answer`` differs from the task."""
        context = context or {}
        if TASK_COLUMN not in context:
            raise ValueError(
                f"the row has no {TASK_COLUMN!r} column, so the episode has no workspace. Add {TASK_COLUMN!r} to "
                f"context_fields in the training config, or pass --context_fields {TASK_COLUMN} to the eval."
            )
        task = Task.from_json(context[TASK_COLUMN])
        if context.get(ANSWER_KEY) != task.answer:
            raise ValueError(
                f"task {task.seed}: the {ANSWER_KEY!r} column holds {context.get(ANSWER_KEY)!r} and the "
                f"{TASK_COLUMN!r} column holds {task.answer!r}. Write the dataset again with frugal_agent.generate."
            )
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[_TASK_KEY] = task
        trajectory.info[EPISODE_SLICES_KEY] = {"default_tag": task.default_tag, "difficulty": f"d{task.difficulty}"}
        return trajectory

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        messages = [message.to_dict() for message in trajectory.messages]
        episode = episode_from_messages(messages, self._final_answer(trajectory))
        grade = grade_episode(trajectory.info[_TASK_KEY], episode)
        trajectory.info[GRADE_KEY] = grade.to_dict()
        reward = arm_b_reward(grade, self.tool_cost_weight, self.tool_cost_cap)
        return EpisodeGrade(reward.objective, shaping={TOOL_COST_COMPONENT: reward.tool_cost})


register_environment(ENVIRONMENT_TYPE, lambda env_config: FrugalAgentEnvironment(**env_config))
