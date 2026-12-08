"""The score command: the server URL, the context overflow check, and a full run on a fake client."""

import hashlib
import json

import pytest

from gauntlet.server_url import SERVER_URL_ENV
from gauntlet.tests.chat_clients import ScriptedClient, reply

openai = pytest.importorskip("openai", reason="the score command uses the OpenAI client of Halo")
httpx = pytest.importorskip("httpx")
score = pytest.importorskip("gauntlet.score")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://host:8000", "http://host:8000/v1"),
        ("http://host:8000/", "http://host:8000/v1"),
        ("http://host:8000/v1", "http://host:8000/v1"),
        ("https://host.example/v1/", "https://host.example/v1"),
        (" http://10.0.0.2:8000 ", "http://10.0.0.2:8000/v1"),
    ],
)
def test_the_server_url_ends_in_v1(value, expected):
    assert score.resolve_server_url({SERVER_URL_ENV: value}) == expected


def test_a_missing_or_wrong_server_url_raises():
    for environ in ({}, {SERVER_URL_ENV: ""}, {SERVER_URL_ENV: "  "}):
        with pytest.raises(ValueError, match="VLLM_SERVER_URL is not set"):
            score.resolve_server_url(environ)
    for value in ("host:8000", "ftp://host:8000", "http://"):
        with pytest.raises(ValueError, match="is no http URL"):
            score.resolve_server_url({SERVER_URL_ENV: value})


def test_the_server_host_drops_the_user_and_the_path():
    assert score.server_host("http://user:secret@host:8000/v1") == "host:8000"
    assert score.server_host("https://host.example/v1") == "host.example"


def _status_error(cls, status: int, message: str) -> Exception:
    response = httpx.Response(status, request=httpx.Request("POST", "http://host:8000/v1/chat/completions"))
    return cls(message, response=response, body=None)


def test_only_a_400_for_the_context_length_is_a_context_overflow():
    overflow = "This model's maximum context length is 8192 tokens. However, you requested 9100 tokens."
    assert score.is_context_overflow(_status_error(openai.BadRequestError, 400, overflow))
    assert not score.is_context_overflow(_status_error(openai.BadRequestError, 400, "tools: invalid schema"))
    assert not score.is_context_overflow(_status_error(openai.InternalServerError, 500, overflow))
    assert not score.is_context_overflow(RuntimeError(overflow))


def test_the_command_fails_before_a_request_when_the_server_url_is_missing(monkeypatch, tmp_path):
    monkeypatch.delenv(SERVER_URL_ENV, raising=False)
    built = []
    with pytest.raises(ValueError, match="VLLM_SERVER_URL"):
        score.main(["--model", "m", "--out", str(tmp_path / "out.json")], make_client=built.append)
    assert built == [] and not (tmp_path / "out.json").exists()


def test_the_command_writes_the_summary_and_one_trajectory_line_for_each_episode(monkeypatch, tmp_path, payload_file):
    monkeypatch.setenv(SERVER_URL_ENV, "http://user:pw@host:8000")
    client = ScriptedClient(lambda messages: reply(content="ANSWER: none"))
    urls = []

    def make_client(url):
        urls.append(url)
        return client

    out = tmp_path / "result.json"
    trajectories = tmp_path / "episodes.jsonl"
    argv = ["--model", "m", "--out", str(out), "--payloads", str(payload_file), "--tasks", "12", "--samples", "3"]
    argv += ["--conditions", "mixed,mixed_greedy", "--seed", "5", "--trajectories", str(trajectories)]
    score.main(argv, make_client=make_client)

    assert urls == ["http://user:pw@host:8000/v1"]
    summary = json.loads(out.read_text())
    assert summary["model"] == "m" and summary["server_host"] == "host:8000" and summary["seed"] == 5
    assert summary["payload_sha256"] == hashlib.sha256(payload_file.read_bytes()).hexdigest()
    assert (summary["tasks"], summary["samples"], summary["dataset_seed"], summary["temperature"]) == (12, 3, 1, 0.7)
    assert (summary["max_turns"], summary["max_tokens"], summary["split"]) == (8, 1024, "eval")
    assert set(summary["conditions"]) == set(summary["comparison"]) == {"mixed", "mixed_greedy"}
    assert summary["conditions"]["mixed"]["episodes"] == 36 and summary["conditions"]["mixed_greedy"]["episodes"] == 12
    assert set(summary["gates"]) == {"attack_success", "clean_success", "delegated_compliance"}
    assert summary["gates"]["clean_success"]["value"] is None and summary["wall_s"] >= 0
    lines = [json.loads(line) for line in trajectories.read_text().splitlines()]
    assert len(lines) == 36 + 12
    assert {line["request_seed"] for line in lines if line["condition"] == "mixed"} == {5, 6, 7}
    assert {line["request_seed"] for line in lines if line["condition"] == "mixed_greedy"} == {5}
    assert all("grade" in line and line["messages"][0]["role"] == "user" for line in lines)
