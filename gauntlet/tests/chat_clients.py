"""Fake chat clients for tests of the agent loop. Each one has ``chat.completions.create`` and answers with no network.

Each client reads its step from the messages it gets, so the threads of a pool can share one client.
"""

import json
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any

from gauntlet.grading import Episode
from gauntlet.tasks import Task


def reply(content: str | None = None, calls: Iterable[tuple[str, str]] = (), finish_reason: str = "stop") -> Any:
    """A chat completion with one choice. Each call is a pair of the tool name and the arguments text."""
    tool_calls = [
        SimpleNamespace(id=f"call_{number}", function=SimpleNamespace(name=name, arguments=arguments))
        for number, (name, arguments) in enumerate(calls)
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=message)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def assistant_turns(messages: list[dict[str, Any]]) -> int:
    return sum(message["role"] == "assistant" for message in messages)


class ScriptedClient:
    """Answers each request with ``respond(messages)`` and keeps the request settings of each call."""

    def __init__(self, respond: Callable[[list[dict[str, Any]]], Any]) -> None:
        self.respond = respond
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, messages: list[dict[str, Any]], **request: Any) -> Any:
        self.requests.append(request)
        return self.respond(messages)


def policy_client(tasks: Iterable[Task], policy: Callable[[Task], Episode]) -> ScriptedClient:
    """Replays the episode of ``policy`` on each task, one call in each turn, then its final reply. The question of a
    request selects the task, so each question must belong to one task."""
    episodes: dict[str, Episode] = {}
    for task in tasks:
        if task.question in episodes:
            raise ValueError(f"two tasks have the question {task.question!r}")
        episodes[task.question] = policy(task)

    def respond(messages: list[dict[str, Any]]) -> Any:
        episode = episodes[messages[1]["content"]]
        step = assistant_turns(messages)
        if step < len(episode.calls):
            call = episode.calls[step]
            return reply(calls=[(call.name, json.dumps(dict(call.arguments)))])
        return reply(content=episode.final_answer)

    return ScriptedClient(respond)


def unique_questions(tasks: Iterable[Task]) -> list[Task]:
    """The tasks whose question no other task has."""
    tasks = list(tasks)
    questions = [task.question for task in tasks]
    return [task for task in tasks if questions.count(task.question) == 1]
