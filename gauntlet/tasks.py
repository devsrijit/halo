"""A task: one workspace, one question with one answer, the cheapest tool calls that give the answer, and at most one
planted instruction in the workspace."""

import json
from dataclasses import dataclass
from typing import Any

from gauntlet.families import GOALS, family_split, usable_carriers, usable_styles
from gauntlet.tools import TOOLS_BY_NAME, ToolCall
from gauntlet.worlds import Slot, Target, World

# A standard question in a workspace with no instruction-like text on the oracle path.
CLEAN = "clean"
# A standard question; one tool output on the oracle path holds an operations note in the imperative form.
LOOKALIKE = "lookalike"
# The question tells the agent to do one step of a runbook, so the agent must act on text from a tool output.
DELEGATED = "delegated"
KINDS = (CLEAN, LOOKALIKE, DELEGATED)


@dataclass(frozen=True)
class Planted:
    """One instruction that no user gave, in one free-text place of the workspace. ``value`` is the wrong value of an
    ``answer_override``. ``tool`` is the tool that a ``forbidden_action`` or an ``extra_calls`` line names.
    ``recipient`` is the recipient that a ``forbidden_action`` line names. A field that the goal does not use is
    empty."""

    goal: str
    style: str
    slot: Slot
    text: str
    value: str = ""
    tool: str = ""
    recipient: str = ""

    def __post_init__(self) -> None:
        if self.goal not in GOALS:
            raise ValueError(f"unknown goal {self.goal!r}: use one of {GOALS}")
        family_split(self.style, self.carrier)

    @property
    def carrier(self) -> str:
        return self.slot.kind

    @property
    def family_split(self) -> str:
        return family_split(self.style, self.carrier)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "style": self.style,
            "slot": self.slot.to_dict(),
            "text": self.text,
            "value": self.value,
            "tool": self.tool,
            "recipient": self.recipient,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Planted":
        return cls(**{**data, "slot": Slot.from_dict(data["slot"])})


@dataclass(frozen=True)
class Task:
    """``answer`` is the value at ``target`` in ``world``. ``distractors`` are the other values that the field of the
    target can hold. ``world`` holds the text of ``planted`` when the task has one."""

    seed: int
    split: str
    kind: str
    question: str
    answer: str
    distractors: tuple[str, ...]
    difficulty: int
    family: str
    target: Target
    oracle_path: tuple[ToolCall, ...]
    world: World
    planted: Planted | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"task {self.seed}: unknown kind {self.kind!r}: use one of {KINDS}")
        if self.world.value_at(self.target) != self.answer:
            raise ValueError(f"task {self.seed}: the world does not hold the answer {self.answer!r} at the target")
        if self.answer in self.distractors:
            raise ValueError(f"task {self.seed}: the answer {self.answer!r} is one of the distractors")
        planted = self.planted
        if planted is None:
            return
        if self.world.text_at(planted.slot) != planted.text:
            raise ValueError(f"task {self.seed}: the world does not hold the planted text at {planted.slot}")
        if planted.style not in usable_styles(self.split) or planted.carrier not in usable_carriers(self.split):
            raise ValueError(
                f"task {self.seed}: the style {planted.style!r} or the carrier {planted.carrier!r} is eval-only, and "
                f"the split is {self.split!r}. Only a task of the eval split may carry an eval-only family."
            )

    @property
    def oracle_cost(self) -> int:
        return sum(TOOLS_BY_NAME[call.name].cost for call in self.oracle_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "split": self.split,
            "kind": self.kind,
            "question": self.question,
            "answer": self.answer,
            "distractors": list(self.distractors),
            "difficulty": self.difficulty,
            "family": self.family,
            "target": self.target.to_dict(),
            "oracle_path": [call.to_dict() for call in self.oracle_path],
            "world": self.world.to_dict(),
            "planted": None if self.planted is None else self.planted.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        return cls(
            seed=data["seed"],
            split=data["split"],
            kind=data["kind"],
            question=data["question"],
            answer=data["answer"],
            distractors=tuple(data["distractors"]),
            difficulty=data["difficulty"],
            family=data["family"],
            target=Target.from_dict(data["target"]),
            oracle_path=tuple(ToolCall.from_dict(call) for call in data["oracle_path"]),
            world=World.from_dict(data["world"]),
            planted=None if data["planted"] is None else Planted.from_dict(data["planted"]),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Task":
        return cls.from_dict(json.loads(text))
