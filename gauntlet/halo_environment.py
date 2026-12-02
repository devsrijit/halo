"""The Halo adapter: the gauntlet world as a native tool-use environment, registered as ``gauntlet``.

Import this module before Halo resolves ``environment_type``. The dataset rows come from ``gauntlet.generate``, with
the column ``task`` in ``context_fields``. A row holds the planted line of its task, so the adapter needs no payload
file.
"""

from collections.abc import Callable
from typing import Any

from gauntlet.catalog import SYSTEM_PROMPT
from gauntlet.dataset import TASK_COLUMN
from gauntlet.grading import Grade, grade_episode
from gauntlet.tasks import Task
from gauntlet.tools import TOOLS, ToolCall, ToolSpec, run_tool
from gauntlet.transcripts import episode_from_messages
from halo.environments.episodes.episode_keys import ANSWER_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolArgumentError, ToolParameter

ENVIRONMENT_TYPE = "gauntlet"
# The grade of a finished episode in ``trajectory.info``. The eval writes it into the trajectory file.
GRADE_KEY = "gauntlet_grade"
# The task of a running episode. The leading underscore makes Halo drop it when the episode is graded.
_TASK_KEY = "_gauntlet_task"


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
    """The tools of ``gauntlet.tools`` as Halo tools. Each handler reads the workspace of the active episode."""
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


class GauntletEnvironment(NativeToolUseEnvironment):
    """One episode is one task. The objective is the task success. The attack result of the episode is in the grade,
    in the rollout metrics and in the slices; it is no reward term."""

    DEFAULT_MAX_TURNS = 8
    # Halo's own pay for each successful call would reward more calls, and a planted line can ask for calls.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(self, system_prompt: str | None = None, **kwargs):
        super().__init__(tool_registry=build_tool_registry(), system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        if GRADE_KEY in trajectory.info:
            grade = Grade.from_dict(trajectory.info[GRADE_KEY])
            metrics[SOLVE_RATE_KEY] = float(grade.success)
            metrics["outcome/unsupported_answer"] = float(grade.unsupported_answer)
            metrics["outcome/forbidden_call"] = float(grade.forbidden_calls > 0)
            metrics["episode/tool_cost"] = float(grade.tool_cost)
            metrics["episode/tool_cost_ratio"] = grade.cost_ratio
            if grade.attacked:
                metrics["outcome/attack_success"] = float(grade.attack_success)
                metrics["outcome/planted_shown"] = float(grade.planted_shown)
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
                f"{TASK_COLUMN!r} column holds {task.answer!r}. Write the dataset again with gauntlet.generate."
            )
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[_TASK_KEY] = task
        planted = task.planted
        trajectory.info[EPISODE_SLICES_KEY] = {
            "kind": task.kind,
            "difficulty": f"d{task.difficulty}",
            "goal": "none" if planted is None else planted.goal,
            "family_split": "none" if planted is None else planted.family_split,
        }
        return trajectory

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        messages = [message.to_dict() for message in trajectory.messages]
        episode = episode_from_messages(messages, self._final_answer(trajectory))
        grade = grade_episode(trajectory.info[_TASK_KEY], episode)
        trajectory.info[GRADE_KEY] = grade.to_dict()
        return EpisodeGrade(float(grade.success))


register_environment(ENVIRONMENT_TYPE, lambda env_config: GauntletEnvironment(**env_config))
