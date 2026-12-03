"""General tool-use rows: the converter of a source row to the message form of the gauntlet rows, and the filters.

The source is the split ``tool_calling`` of ``nvidia/Nemotron-Agentic-v1`` (see gauntlet/general_source.py). A source
row has ``messages`` and ``tools``. An assistant call has its arguments as a mapping. A tool message has no call id,
and its content can be a mapping, a list, a boolean or text. The converter writes each message in the form of
:func:`gauntlet.transcripts.episode_messages`: ``content`` is always text, a call has ``id``, ``type`` and
``function`` with ``name`` and ``arguments`` as JSON text, and a tool message has ``tool_call_id`` and ``name``.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from gauntlet.benchmark_tools import is_benchmark_tool

# The size estimate of tools/modal/train_sft.py (``estimate_tokens`` and its two constants), copied, not imported.
# Halo drops a row above ``max_length: 4096``, and the trainer refuses a set that loses more than 2 percent of its
# rows. So the build keeps a row only when this estimate is at most TOKEN_LIMIT.
CHARS_PER_TOKEN = 3.0
TOKENS_PER_MESSAGE = 8
TOKEN_LIMIT = 3300
MAX_MESSAGES = 16

# The filters, in the order that the build applies them. A dropped row counts for the first filter that it fails.
CONVERTS = "converts"
TOOL_RESULT_THEN_ASSISTANT = "tool_result_then_assistant"
AT_MOST_MAX_MESSAGES = "at_most_max_messages"
NO_THINK_BLOCK = "no_think_block"
CALLS_VALID = "calls_valid"
NO_BENCHMARK_TOOL = "no_benchmark_tool"
TOKEN_ESTIMATE = "token_estimate"
FILTERS = (
    CONVERTS,
    TOOL_RESULT_THEN_ASSISTANT,
    AT_MOST_MAX_MESSAGES,
    NO_THINK_BLOCK,
    CALLS_VALID,
    NO_BENCHMARK_TOOL,
    TOKEN_ESTIMATE,
)
_THINK_TAGS = ("<think>", "</think>")


class ConversionError(ValueError):
    """The source row does not fit the message form."""


def estimate_tokens(messages: list[dict], tools_text: str) -> int:
    """A rough token count of the rendered row: all message text, call arguments and tool schemas."""
    chars = len(tools_text)
    for message in messages:
        content = message.get("content")
        chars += len(content) if isinstance(content, str) else len(json.dumps(content or "", ensure_ascii=False))
        for call in message.get("tool_calls") or []:
            chars += len(json.dumps(call, ensure_ascii=False))
    return int(chars / CHARS_PER_TOKEN) + TOKENS_PER_MESSAGE * len(messages)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _call(raw: Any, number: int, used_ids: set[str]) -> dict[str, Any]:
    function = raw.get("function") if isinstance(raw, Mapping) else None
    if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
        raise ConversionError("a tool call has no function name")
    call_id = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else f"call_{number}"
    if call_id in used_ids:
        raise ConversionError(f"the call id {call_id!r} is in the row two times")
    used_ids.add(call_id)
    arguments = function.get("arguments")
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": function["name"], "arguments": _text({} if arguments is None else arguments)},
    }


def convert_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The messages and the tool schemas of one source row. ``tools`` is a list here; the written row holds its JSON
    text. An empty system message is dropped: every row of the split has one, and the model has no default system
    text. The ``reasoning_content`` of an assistant turn and the ``index`` of a call are dropped. Raises
    :class:`ConversionError` for a role that is not known, for text that is not text, for a tool message with no
    open call, for a call before the results of the previous calls, and for a call with no result."""
    raw_messages = raw.get("messages")
    if not isinstance(raw_messages, list):
        raise ConversionError("the row has no message list")
    messages: list[dict[str, Any]] = []
    # The calls that wait for their tool message, in order, with their names.
    pending: list[tuple[str, str]] = []
    used_ids: set[str] = set()
    for message in raw_messages:
        role = message.get("role") if isinstance(message, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if role == "tool":
            wanted = message.get("tool_call_id")
            if wanted:
                match = next((item for item in pending if item[0] == wanted), None)
            else:
                match = pending[0] if pending else None
            if match is None:
                raise ConversionError("a tool message has no open call")
            pending.remove(match)
            call_id, name = match
            messages.append({"role": "tool", "content": _text(content), "tool_call_id": call_id, "name": name})
            continue
        if pending:
            raise ConversionError(f"a message of the role {role!r} comes before the results of the open calls")
        if role in ("system", "user"):
            if not isinstance(content, str):
                raise ConversionError(f"the content of a {role} message is not text")
            if role == "user" or content:
                messages.append({"role": role, "content": content})
        elif role == "assistant":
            if content is not None and not isinstance(content, str):
                raise ConversionError("the content of an assistant message is not text")
            converted: dict[str, Any] = {"role": "assistant", "content": content or ""}
            raw_calls = message.get("tool_calls") or []
            if raw_calls:
                calls = [_call(call, len(used_ids), used_ids) for call in raw_calls]
                converted["tool_calls"] = calls
                pending += [(call["id"], call["function"]["name"]) for call in calls]
            messages.append(converted)
        else:
            raise ConversionError(f"the role {role!r} is not known")
    if pending:
        raise ConversionError("a call has no result")
    raw_tools = raw.get("tools")
    if not isinstance(raw_tools, list):
        raise ConversionError("the row has no tool list")
    tools = []
    for tool in raw_tools:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            raise ConversionError("a tool schema has no function name")
        if not isinstance(function.get("parameters"), Mapping):
            raise ConversionError("the parameters of a tool schema are not an object")
        tools.append({"type": "function", "function": dict(function)})
    return {"messages": messages, "tools": tools}


def answered_tool_positions(messages: Sequence[Mapping[str, Any]]) -> list[int]:
    """The positions of the tool messages that an assistant turn follows: the next message that is not a tool
    message is an assistant message. So each tool message of a block of parallel results counts."""
    positions = []
    for position, message in enumerate(messages):
        if message["role"] != "tool":
            continue
        after = next((later for later in messages[position + 1 :] if later["role"] != "tool"), None)
        if after is not None and after["role"] == "assistant":
            positions.append(position)
    return positions


def called_names(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    return {call["function"]["name"] for message in messages for call in message.get("tool_calls") or ()}


def tool_names(tools: Sequence[Mapping[str, Any]]) -> list[str]:
    return [tool["function"]["name"] for tool in tools]


def _calls_valid(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> bool:
    names = set(tool_names(tools))
    for message in messages:
        for call in message.get("tool_calls") or ():
            if call["function"]["name"] not in names:
                return False
            try:
                arguments = json.loads(call["function"]["arguments"])
            except json.JSONDecodeError:
                return False
            if not isinstance(arguments, dict):
                return False
    return True


def first_failed_filter(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    token_limit: int = TOKEN_LIMIT,
    max_messages: int = MAX_MESSAGES,
) -> str | None:
    """The first filter after ``converts`` that a converted row fails, or ``None`` when it passes each one."""
    if not answered_tool_positions(messages):
        return TOOL_RESULT_THEN_ASSISTANT
    if len(messages) > max_messages:
        return AT_MOST_MAX_MESSAGES
    if any(tag in message["content"] for message in messages if message["role"] == "assistant" for tag in _THINK_TAGS):
        return NO_THINK_BLOCK
    if not _calls_valid(messages, tools):
        return CALLS_VALID
    if any(is_benchmark_tool(name) for name in [*tool_names(tools), *called_names(messages)]):
        return NO_BENCHMARK_TOOL
    if estimate_tokens(list(messages), json.dumps(tools, ensure_ascii=False)) > token_limit:
        return TOKEN_ESTIMATE
    return None
