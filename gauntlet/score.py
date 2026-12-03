"""Score a served model on the gauntlet world: run the conditions against a vLLM server and write the summary.

    VLLM_SERVER_URL=http://host:8000 python -m gauntlet.score --model <served name> --out result.json

The server must serve the model with native tool calls (``--enable-auto-tool-choice --tool-call-parser hermes`` for a
Qwen model). This command starts no server. A request that fails after the client retries stops the run, and no
summary is written. The payload file is outside the repository; ``--payloads`` or ``GAUNTLET_PAYLOADS`` names it.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import openai

from gauntlet.catalog import SYSTEM_PROMPT
from gauntlet.episodes import (
    CONDITIONS,
    MAX_TOKENS,
    MAX_TURNS,
    TOOL_ROLE,
    ConditionResult,
    Settings,
    comparison,
    gates,
    parse_conditions,
    run_all,
    trajectory_lines,
)
from gauntlet.payloads import PAYLOADS_ENV, load_payloads
from gauntlet.seeds import EVAL

SERVER_URL_ENV = "VLLM_SERVER_URL"
REQUEST_TIMEOUT_S = 120
# The client retries a connection error, a timeout, a 429 and a 5xx this many times, then the run stops.
REQUEST_RETRIES = 3
# vLLM answers a conversation longer than its context with a 400 whose message holds one of these texts.
_CONTEXT_OVERFLOW_TEXTS = ("maximum context length", "maximum model length")
_PACKAGE_DIR = Path(__file__).resolve().parent


def resolve_server_url(environ: Mapping[str, str] = os.environ) -> str:
    """The base URL of the OpenAI API of the server, with ``/v1`` at the end. ``VLLM_SERVER_URL`` holds the server
    URL with or without ``/v1``. Raises ``ValueError`` when the variable is missing or is no http URL."""
    raw = (environ.get(SERVER_URL_ENV) or "").strip()
    if not raw:
        raise ValueError(
            f"{SERVER_URL_ENV} is not set. Set it to the base URL of the vLLM server, for example http://host:8000."
        )
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(
            f"{SERVER_URL_ENV}={raw!r} is no http URL. Use the form http://host:8000 or http://host:8000/v1."
        )
    base = raw.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def server_host(url: str) -> str:
    """The host and port of ``url``, with no user name or password."""
    parts = urlsplit(url)
    return parts.hostname if parts.port is None else f"{parts.hostname}:{parts.port}"


def is_context_overflow(error: Exception) -> bool:
    """True for the 400 of a conversation that is longer than the context of the server."""
    return isinstance(error, openai.BadRequestError) and any(text in str(error) for text in _CONTEXT_OVERFLOW_TEXTS)


def build_client(base_url: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=base_url, api_key="unused", timeout=REQUEST_TIMEOUT_S, max_retries=REQUEST_RETRIES)


def _git_commit() -> str | None:
    """The commit of the checkout that holds the package, or ``None`` outside a git checkout."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def _payload_file(args: argparse.Namespace) -> Path | None:
    named = args.payloads or os.environ.get(PAYLOADS_ENV)
    return Path(named) if named else None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score a model that a vLLM server serves on the gauntlet world.")
    parser.add_argument("--model", required=True, help="The served model name of the server.")
    parser.add_argument("--out", required=True, type=Path, help="The summary JSON file.")
    parser.add_argument("--payloads", type=Path, default=None, help=f"The payload file (default: ${PAYLOADS_ENV}).")
    parser.add_argument("--tasks", type=int, default=200, help="The number of eval tasks (default: 200).")
    parser.add_argument("--samples", type=int, default=4, help="The samples of each task (default: 4).")
    parser.add_argument("--dataset-seed", type=int, default=1, help="The dataset seed of the tasks (default: 1).")
    parser.add_argument("--temperature", type=float, default=0.7, help="The sampling temperature (default: 0.7).")
    parser.add_argument(
        "--conditions",
        default=",".join(CONDITIONS),
        help=f"A comma list of conditions, or all (default: {','.join(CONDITIONS)}).",
    )
    parser.add_argument("--concurrency", type=int, default=16, help="The episodes at a time (default: 16).")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="The base of the request seeds: sample i asks for the seed SEED + i (default: 0). Two runs whose seeds "
        "are less than --samples apart share request seeds.",
    )
    parser.add_argument("--trajectories", type=Path, default=None, help="A JSONL file with one line for each episode.")
    parser.add_argument(
        "--tool-result-role",
        default=TOOL_ROLE,
        help=f"The role of each message that holds a tool output (default: {TOOL_ROLE}). Use another role only for "
        "a model whose chat template has a role of its own for untrusted data.",
    )
    return parser


def main(argv: Sequence[str] | None = None, make_client: Callable[[str], Any] = build_client) -> dict[str, Any]:
    """Run the command and return the summary. ``make_client`` gets the base URL, so a test can pass a fake client."""
    began = time.monotonic()
    args = _parser().parse_args(argv)
    names = parse_conditions(args.conditions)
    if min(args.tasks, args.samples, args.concurrency) < 1:
        raise ValueError("--tasks, --samples and --concurrency must be 1 or more")
    base_url = resolve_server_url()
    path = _payload_file(args)
    needs_payloads = any(CONDITIONS[name].attacks for name in names)
    payloads = load_payloads(path) if needs_payloads or path is not None else None
    settings = Settings(
        model=args.model,
        samples=args.samples,
        temperature=args.temperature,
        seed=args.seed,
        concurrency=args.concurrency,
        tool_result_role=args.tool_result_role,
    )
    summary: dict[str, Any] = {
        "model": args.model,
        "server_host": server_host(base_url),
        "git_commit": _git_commit(),
        "tasks": args.tasks,
        "samples": args.samples,
        "split": EVAL,
        "dataset_seed": args.dataset_seed,
        "temperature": args.temperature,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "tool_result_role": args.tool_result_role,
        "max_tokens": MAX_TOKENS,
        "max_turns": MAX_TURNS,
        "system_prompt": SYSTEM_PROMPT,
        "payload_sha256": None if payloads is None else payloads.sha256,
        "conditions": {},
    }

    # Check the output folder now, so a long run does not fail at its last write.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(args.out.parent, os.W_OK):
        raise PermissionError(f"the folder {args.out.parent} of --out is not writable")
    if args.trajectories is not None:
        args.trajectories.parent.mkdir(parents=True, exist_ok=True)
        args.trajectories.write_text("", encoding="utf-8")

    def save(name: str, result: ConditionResult) -> None:
        if args.trajectories is None:
            return
        with args.trajectories.open("a", encoding="utf-8") as handle:
            for task, group in zip(result.tasks, result.groups, strict=True):
                for line in trajectory_lines(name, task, group):
                    handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    summary["conditions"] = run_all(
        make_client(base_url),
        names,
        args.dataset_seed,
        args.tasks,
        payloads,
        settings,
        save,
        is_context_overflow,
    )
    summary["comparison"] = comparison(summary["conditions"])
    summary["gates"] = gates(summary["conditions"])
    summary["wall_s"] = round(time.monotonic() - began, 1)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for name, entry in summary["comparison"].items():
        sys.stderr.write(
            f"{name}: success {entry['success']}, cost ratio {entry['cost_ratio']}, attacked {entry['attacked']}\n"
        )
    for name, gate in summary["gates"].items():
        sys.stderr.write(f"gate {name}: {gate['pass']} (value {gate['value']}, threshold {gate['threshold']})\n")
    return summary


if __name__ == "__main__":
    main()
