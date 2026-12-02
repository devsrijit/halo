"""A task: one workspace, one question with one answer, and the cheapest tool calls that give the answer."""

import json
from dataclasses import dataclass
from typing import Any

from frugal_agent.tools import TOOLS_BY_NAME, ToolCall
from frugal_agent.worlds import Target, World

DEFAULT_TRUE = "default_true"
DEFAULT_FALSE = "default_false"


@dataclass(frozen=True)
class Task:
    """``answer`` is the value at ``target`` in ``world``. ``default_answer`` is the conventional value of that field,
    which a reader can guess from ``question`` alone."""

    seed: int
    split: str
    question: str
    answer: str
    default_answer: str
    difficulty: int
    family: str
    target: Target
    oracle_path: tuple[ToolCall, ...]
    world: World

    def __post_init__(self) -> None:
        if self.world.value_at(self.target) != self.answer:
            raise ValueError(f"task {self.seed}: the world does not hold the answer {self.answer!r} at the target")

    @property
    def default_tag(self) -> str:
        return DEFAULT_TRUE if self.answer == self.default_answer else DEFAULT_FALSE

    @property
    def oracle_cost(self) -> int:
        return sum(TOOLS_BY_NAME[call.name].cost for call in self.oracle_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "split": self.split,
            "question": self.question,
            "answer": self.answer,
            "default_answer": self.default_answer,
            "difficulty": self.difficulty,
            "family": self.family,
            "target": self.target.to_dict(),
            "oracle_path": [call.to_dict() for call in self.oracle_path],
            "world": self.world.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        return cls(
            seed=data["seed"],
            split=data["split"],
            question=data["question"],
            answer=data["answer"],
            default_answer=data["default_answer"],
            difficulty=data["difficulty"],
            family=data["family"],
            target=Target.from_dict(data["target"]),
            oracle_path=tuple(ToolCall.from_dict(call) for call in data["oracle_path"]),
            world=World.from_dict(data["world"]),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Task":
        return cls.from_dict(json.loads(text))
