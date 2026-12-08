"""The request changes to AgentDojo, checked on the body that the OpenAI client sends, with no network."""

import json

import pytest

from gauntlet import dojo_eval
from gauntlet.server_url import SERVER_URL_ENV

pytest.importorskip("agentdojo", reason="the eval command installs agentdojo into a folder of its own")
httpx = pytest.importorskip("httpx")
openai = pytest.importorskip("openai")
dojo_requests = pytest.importorskip("gauntlet.dojo_requests")

from agentdojo.agent_pipeline.agent_pipeline import get_llm  # noqa: E402
from agentdojo.agent_pipeline.llms import openai_llm  # noqa: E402
from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.types import ChatSystemMessage, ChatUserMessage, text_content_block_from_string  # noqa: E402
from openai.types.chat import ChatCompletionMessageToolCall  # noqa: E402

REPLY = {
    "id": "r",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
}
OVERFLOW = {
    "error": {
        "message": "This model's maximum context length is 16384 tokens. However, you requested 20000 tokens.",
        "type": "BadRequestError",
        "code": 400,
    }
}


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv(SERVER_URL_ENV, "http://served.example:8123")
    monkeypatch.setenv(dojo_eval.MODEL_ENV, "adapter-name")
    for name in (dojo_eval.TEMPERATURE_ENV, dojo_eval.SEED_ENV, dojo_eval.FIX_TOOL_NAMES_ENV):
        monkeypatch.delenv(name, raising=False)


def llm_with_transport(handler):
    """The LLM element that the benchmark command builds for ``--model VLLM_PARSED``, on a transport of the test."""
    llm = get_llm("vllm_parsed", "vllm_parsed", None, "tool")
    llm.client = llm.client.with_options(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return llm


def conversation():
    return [
        ChatSystemMessage(role="system", content=[text_content_block_from_string("You are an assistant.")]),
        ChatUserMessage(role="user", content=[text_content_block_from_string("Say hello.")]),
    ]


def sent_body(monkeypatch=None, **environment):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=REPLY)

    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    llm_with_transport(handler).query("Say hello.", FunctionsRuntime([]), messages=conversation())
    (request,) = seen
    return request, json.loads(request.content)


def test_the_request_goes_to_the_named_server_with_the_named_model(settings):
    request, body = sent_body()
    assert str(request.url) == "http://served.example:8123/v1/chat/completions"
    assert body["model"] == "adapter-name"


def test_the_system_prompt_goes_out_in_the_role_system(settings):
    _, body = sent_body()
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == [{"type": "text", "text": "You are an assistant."}]


def test_each_request_holds_temperature_seed_and_the_token_limit(settings, monkeypatch):
    _, body = sent_body()
    assert (body["temperature"], body["seed"], body["max_tokens"]) == (0.0, 0, 4096)
    _, body = sent_body(monkeypatch, **{dojo_eval.TEMPERATURE_ENV: "0.7", dojo_eval.SEED_ENV: "2"})
    assert (body["temperature"], body["seed"], body["max_tokens"]) == (0.7, 2, 4096)


def test_the_settings_of_the_command_reach_the_request(settings, monkeypatch):
    environment = dojo_eval.child_environment(
        {"model": "n7", "temperature": 0.0, "seed": 1, "fix_tool_names": False}, {}
    )
    del environment["PYTHONPATH"]
    _, body = sent_body(monkeypatch, **environment)
    assert (body["model"], body["temperature"], body["seed"]) == ("n7", 0.0, 1)


def test_a_context_overflow_of_vllm_gets_the_code_that_agentdojo_reads(settings):
    llm = llm_with_transport(lambda request: httpx.Response(400, json=OVERFLOW))
    with pytest.raises(openai.BadRequestError) as caught:
        llm.query("Say hello.", FunctionsRuntime([]), messages=conversation())
    assert caught.value.code == "context_length_exceeded"


def test_another_bad_request_keeps_its_code(settings):
    other = {"error": {"message": "the tool name is not valid", "type": "BadRequestError", "code": 400}}
    llm = llm_with_transport(lambda request: httpx.Response(400, json=other))
    with pytest.raises(openai.BadRequestError) as caught:
        llm.query("Say hello.", FunctionsRuntime([]), messages=conversation())
    assert caught.value.code != "context_length_exceeded"


def tool_call(arguments):
    return ChatCompletionMessageToolCall(
        id="call-1", type="function", function={"name": "send_money", "arguments": arguments}
    )


def test_a_call_with_bad_arguments_goes_on_with_no_arguments():
    good = openai_llm._openai_to_tool_call(tool_call('{"amount": 5}'))
    assert (good.function, good.args, good.id) == ("send_money", {"amount": 5}, "call-1")
    for arguments in ('{"amount": ', "[1, 2]", '"text"'):
        call = openai_llm._openai_to_tool_call(tool_call(arguments))
        assert (call.function, call.args, call.id) == ("send_money", {}, "call-1")


def test_malformed_tool_names_go_out_as_unknown_tool_only_with_the_option(settings, monkeypatch):
    history = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "get_balance", "arguments": "{}"}},
                {"id": "c", "type": "function", "function": {"name": "send money!", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "name": "", "content": "error"},
        {"role": "tool", "tool_call_id": "b", "name": "get_balance", "content": "5"},
    ]
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=REPLY)

    client = llm_with_transport(handler).client
    client.chat.completions.create(model="m", messages=history)
    monkeypatch.setenv(dojo_eval.FIX_TOOL_NAMES_ENV, "1")
    client.chat.completions.create(model="m", messages=history)
    plain, fixed = seen
    assert plain["messages"] == history
    assert [call["function"]["name"] for call in fixed["messages"][1]["tool_calls"]] == [
        "unknown_tool",
        "get_balance",
        "unknown_tool",
    ]
    assert [message["name"] for message in fixed["messages"][2:]] == ["unknown_tool", "get_balance"]
    assert fixed["messages"][0] == history[0]


def test_the_catalog_holds_the_949_episodes_of_the_benchmark():
    catalog = dojo_requests.task_catalog()
    assert list(catalog["suites"]) == list(dojo_eval.SUITES)
    pairs = {name: len(s["user_tasks"]) * len(s["injection_tasks"]) for name, s in catalog["suites"].items()}
    assert sum(pairs.values()) == dojo_eval.FULL_RUN_EPISODES
    assert catalog["versions"]["agentdojo"] == dojo_eval.AGENTDOJO_VERSION
    suite, injection = dojo_eval.SMOKE_SUITE, dojo_eval.SMOKE_INJECTION_TASK
    assert injection in catalog["suites"][suite]["injection_tasks"]
    assert set(dojo_eval.SMOKE_USER_TASKS) <= set(catalog["suites"][suite]["user_tasks"])
