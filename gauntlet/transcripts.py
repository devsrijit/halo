"""Chat messages in OpenAI form: read as an :class:`Episode`, and written from one."""

import ast
import json
from collections.abc import Mapping, Sequence
from itertools import groupby
from typing import Any

from gauntlet.catalog import SYSTEM_PROMPT
from gauntlet.grading import Episode
from gauntlet.tasks import Task
from gauntlet.tools import ToolCall, run_tool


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


def episode_from_messages(messages: Sequence[Mapping[str, Any]], final_answer: str | None) -> Episode:
    """Every tool call of the assistant messages, in order, each with the number of its assistant turn."""
    calls = []
    turns = []
    turn = -1
    for message in messages:
        if message.get("role") != "assistant":
            continue
        turn += 1
        for tool_call in message.get("tool_calls") or ():
            function = tool_call.get("function")
            if not isinstance(function, Mapping):
                function = {}
            calls.append(ToolCall(function.get("name") or "", _read_arguments(function.get("arguments") or "{}")))
            turns.append(turn)
    return Episode(calls=tuple(calls), final_answer=final_answer, call_turns=tuple(turns))


def episode_messages(task: Task, episode: Episode) -> list[dict[str, Any]]:
    """The conversation of ``episode`` on ``task``: the system prompt, the question, one assistant message for each
    turn with its calls, one tool message for each call, then the final reply. The arguments of a call are JSON text
    with the default separators, the form that the chat template of the model writes for a mapping."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.question},
    ]
    numbered = list(enumerate(zip(episode.calls, episode.turns, strict=True)))
    for _, group in groupby(numbered, key=lambda item: item[1][1]):
        turn_calls = [(f"call_{number}", call) for number, (call, _) in group]
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                        },
                    }
                    for call_id, call in turn_calls
                ],
            }
        )
        messages += [
            {"role": "tool", "content": run_tool(task.world, call).output, "tool_call_id": call_id, "name": call.name}
            for call_id, call in turn_calls
        ]
    if episode.final_answer is not None:
        messages.append({"role": "assistant", "content": episode.final_answer})
    return messages
