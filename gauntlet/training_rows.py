"""Training rows: the oracle's conversation on a task, in the form that Halo's SFT reads.

A row is the dataset row of the task plus two columns. ``messages`` is the conversation in OpenAI form, as a list.
``tools`` is the tool schemas as JSON text, in the order and with the keys that the environment sends to the server.
"""

import json
from typing import Any

from gauntlet.dataset import task_to_row
from gauntlet.policies import oracle_policy
from gauntlet.seeds import TRAIN
from gauntlet.tasks import Task
from gauntlet.tools import TOOLS
from gauntlet.transcripts import episode_messages

MESSAGES_COLUMN = "messages"
TOOLS_COLUMN = "tools"
TOOLS_TEXT = json.dumps([tool.openai_schema() for tool in TOOLS], ensure_ascii=False)


def training_row(task: Task) -> dict[str, Any]:
    """The row of the oracle's episode on ``task``. Raises ``ValueError`` for a task outside the train split."""
    if task.split != TRAIN:
        raise ValueError(f"task {task.seed} is of the split {task.split!r}; a training row takes a train task only")
    messages = episode_messages(task, oracle_policy(task))
    return {**task_to_row(task), MESSAGES_COLUMN: messages, TOOLS_COLUMN: TOOLS_TEXT}


def row_chars(row: dict[str, Any]) -> int:
    """The characters of the tool schemas, the message contents and the call arguments of ``row``."""
    calls = [call for message in row[MESSAGES_COLUMN] for call in message.get("tool_calls", ())]
    return (
        len(row[TOOLS_COLUMN])
        + sum(len(message["content"]) for message in row[MESSAGES_COLUMN])
        + sum(len(call["function"]["name"]) + len(call["function"]["arguments"]) for call in calls)
    )
