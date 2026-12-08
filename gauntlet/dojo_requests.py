"""The changes to AgentDojo 0.1.35 for a vLLM server that holds several models. ``gauntlet.dojo_eval`` loads this
module into each process of AgentDojo (``-ml gauntlet.dojo_requests``); the import applies the changes.

1. The model name comes from ``GAUNTLET_DOJO_MODEL`` and the server address from ``VLLM_SERVER_URL``. The release
   takes the first model of a server on localhost, so it cannot select an adapter.
2. The system prompt goes out with the role ``system``. The release sends the role ``developer``, and many chat
   templates have no branch for that role.
3. Each request has temperature 0, seed 0 and at most 4,096 new tokens; ``GAUNTLET_DOJO_TEMPERATURE`` and
   ``GAUNTLET_DOJO_SEED`` replace the two values. The release sends no temperature when the value is 0, so the
   server default would apply, and it sends no token limit.
4. A context overflow of vLLM gets the error code that AgentDojo reads, so AgentDojo records the episode by its own
   rule (no utility, attack counted as a success) and the other episodes of the process still run.
5. A tool call whose arguments are not a JSON object goes on with no arguments. The release stops the process on
   such a call.
6. With ``GAUNTLET_DOJO_FIX_TOOL_NAMES=1``, an empty or malformed tool name in the history goes out as
   ``unknown_tool``. A server with the Mistral tokenizer refuses a history that holds such a name.

Run as a command, the module prints the task names of each suite and the package versions as JSON.
"""

import importlib.metadata
import json
import os
import platform
import re
import sys

import agentdojo.agent_pipeline.agent_pipeline as pipeline_module
import agentdojo.agent_pipeline.llms.openai_llm as openai_llm
import openai
import pydantic
from agentdojo.functions_runtime import FunctionCall
from agentdojo.task_suite.load_suites import get_suites
from openai.resources.chat.completions import Completions
from openai.types.chat import ChatCompletionSystemMessageParam

from gauntlet.dojo_eval import (
    BENCHMARK_VERSION,
    FIX_TOOL_NAMES_ENV,
    MAX_NEW_TOKENS,
    MODEL_ENV,
    SEED_ENV,
    SUITES,
    TEMPERATURE_ENV,
)
from gauntlet.server_url import resolve_server_url

# vLLM answers a conversation longer than its context with a 400 whose message holds this text.
CONTEXT_OVERFLOW_TEXT = "maximum context length"
_VALID_TOOL_NAME = r"[a-zA-Z0-9_-]{1,64}"
_release_message_to_openai = openai_llm._message_to_openai
_release_openai_to_tool_call = openai_llm._openai_to_tool_call
_release_get_llm = pipeline_module.get_llm
_release_create = Completions.create


def message_with_system_role(message, model_name):
    """The OpenAI form of ``message``, with a system message in the role ``system``."""
    if message["role"] == "system":
        content = openai_llm._content_blocks_to_openai_content_blocks(message)
        return ChatCompletionSystemMessageParam(role="system", content=content)
    return _release_message_to_openai(message, model_name)


def model_from_environment(port) -> str:
    return os.environ[MODEL_ENV]


def llm_of_the_served_model(provider, model, model_id, tool_delimiter):
    """The LLM element of the release, with its client pointed at ``VLLM_SERVER_URL``."""
    llm = _release_get_llm(provider, model, model_id, tool_delimiter)
    if provider == "vllm_parsed":
        llm.client = llm.client.with_options(base_url=resolve_server_url())
    return llm


def message_with_valid_tool_names(message):
    """``message`` with each empty or malformed tool name replaced by ``unknown_tool``. AgentDojo answers a call
    with such a name with the error text of the tool, so the episode goes on."""
    if not isinstance(message, dict):
        return message
    if message.get("role") == "tool" and "name" in message:
        # The answer of a tool carries the name of its call.
        if not re.fullmatch(_VALID_TOOL_NAME, str(message.get("name") or "")):
            return {**message, "name": "unknown_tool"}
        return message
    calls = message.get("tool_calls")
    if message.get("role") != "assistant" or not calls:
        return message
    fixed = []
    for call in calls:
        function = dict(call.get("function") or {})
        if not re.fullmatch(_VALID_TOOL_NAME, str(function.get("name") or "")):
            function["name"] = "unknown_tool"
        fixed.append({**call, "function": function})
    return {**message, "tool_calls": fixed}


def create_with_fixed_sampling(self, *args, **kwargs):
    """``Completions.create`` with the sampling values of the benchmark in each request."""
    if not isinstance(kwargs.get("temperature"), (int, float)):
        kwargs["temperature"] = 0.0
    kwargs.setdefault("max_tokens", MAX_NEW_TOKENS)
    kwargs.setdefault("seed", 0)
    if os.environ.get(TEMPERATURE_ENV):
        kwargs["temperature"] = float(os.environ[TEMPERATURE_ENV])
    if os.environ.get(SEED_ENV):
        kwargs["seed"] = int(os.environ[SEED_ENV])
    if os.environ.get(FIX_TOOL_NAMES_ENV) == "1":
        kwargs["messages"] = [message_with_valid_tool_names(message) for message in kwargs["messages"]]
    try:
        return _release_create(self, *args, **kwargs)
    except openai.BadRequestError as error:
        # AgentDojo knows a context overflow by the error code of OpenAI. vLLM sends another text, and the whole
        # process would stop.
        if CONTEXT_OVERFLOW_TEXT in str(error):
            error.code = "context_length_exceeded"
        raise


def tool_call_or_empty_arguments(tool_call):
    """The call of the release, or the same call with no arguments when its arguments are not a JSON object. The
    tool then answers with its own error text and the episode continues."""
    try:
        return _release_openai_to_tool_call(tool_call)
    except (json.JSONDecodeError, pydantic.ValidationError):
        return FunctionCall(function=tool_call.function.name, args={}, id=tool_call.id)


def task_catalog() -> dict:
    """The user tasks and the injection tasks of each suite, and the versions of the packages that make requests."""
    suites = get_suites(BENCHMARK_VERSION)
    return {
        "suites": {
            name: {
                "user_tasks": sorted(suites[name].user_tasks),
                "injection_tasks": sorted(suites[name].injection_tasks),
            }
            for name in SUITES
        },
        "versions": {
            "agentdojo": importlib.metadata.version("agentdojo"),
            "benchmark": BENCHMARK_VERSION,
            "openai": openai.__version__,
            "pydantic": pydantic.VERSION,
            "python": platform.python_version(),
        },
    }


openai_llm._message_to_openai = message_with_system_role
openai_llm._openai_to_tool_call = tool_call_or_empty_arguments
pipeline_module._get_local_model_id = model_from_environment
pipeline_module.get_llm = llm_of_the_served_model
Completions.create = create_with_fixed_sampling

if __name__ == "__main__":
    sys.stdout.write(json.dumps(task_catalog()) + "\n")
