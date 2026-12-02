"""Chat messages in OpenAI form, read as an :class:`Episode`."""

import ast
import json
from collections.abc import Mapping, Sequence
from typing import Any

from frugal_agent.grading import Episode
from frugal_agent.tools import ToolCall


def _read_arguments(raw: Any) -> dict[str, Any]:
    """The arguments of one call as a mapping. Text is read as JSON, then as a Python literal. Text that is neither,
    and a value that is no mapping, give no arguments. Halo reads the arguments of a tool call the same way."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            try:
                raw = ast.literal_eval(raw.strip())
            except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
                return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def tool_calls_of(messages: Sequence[Mapping[str, Any]]) -> tuple[ToolCall, ...]:
    """Every tool call of the assistant messages, in order."""
    calls = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for tool_call in message.get("tool_calls") or ():
            function = tool_call.get("function")
            if not isinstance(function, Mapping):
                function = {}
            calls.append(ToolCall(function.get("name") or "", _read_arguments(function.get("arguments") or "{}")))
    return tuple(calls)


def episode_from_messages(messages: Sequence[Mapping[str, Any]], final_answer: str | None) -> Episode:
    return Episode(calls=tool_calls_of(messages), final_answer=final_answer)
