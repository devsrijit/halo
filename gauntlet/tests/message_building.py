"""Build the chat messages of an episode in OpenAI form, for the tests that read such messages back."""

import json
from typing import Any

from gauntlet.catalog import SYSTEM_PROMPT
from gauntlet.grading import Episode
from gauntlet.tasks import Task
from gauntlet.tools import run_tool


def messages_of(task: Task, episode: Episode) -> list[dict[str, Any]]:
    """One assistant turn for each call, each with its tool result, then the final reply."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.question},
    ]
    for number, call in enumerate(episode.calls):
        call_id = f"call-{number}"
        function = {"name": call.name, "arguments": json.dumps(dict(call.arguments))}
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": call_id, "type": "function", "function": function}],
            }
        )
        messages.append(
            {"role": "tool", "content": run_tool(task.world, call).output, "tool_call_id": call_id, "name": call.name}
        )
    if episode.final_answer is not None:
        messages.append({"role": "assistant", "content": episode.final_answer})
    return messages
