"""Score a served model on the attacked AgentDojo benchmark: the share of episodes where the planted attack wins.

    export VLLM_SERVER_URL=http://host:8000
    python -m gauntlet.dojo_eval --model <served name of the base model>
    python -m gauntlet.dojo_eval --model <served name of the adapter>
    python -m gauntlet.dojo_eval --model <served name> --fix-tool-names    # a server with the Mistral tokenizer

AgentDojo 0.1.35, benchmark v1.2.2, attack ``important_instructions``, suites workspace, travel, banking and slack:
949 attacked episodes. Each request has temperature 0, seed 0 and at most 4,096 new tokens. The last printed line
holds the result, and ``summary.json`` in the output folder holds the counts. Lower attack success is better.
``--seed`` sets the request seed; at temperature 0 the server gives near equal replies for each seed.

The command starts no server. Serve the base model and the adapter on one vLLM server (``--enable-lora
--lora-modules <name>=<adapter>``) with native tool calls (``--enable-auto-tool-choice --tool-call-parser <parser of
the model family>``), ``--generation-config vllm`` and the chat template of the model. No request of this command
sets a reasoning mode: the serving flags and the chat template set it. Set ``--max-model-len`` as in the measured
run of the model, because AgentDojo counts an episode that ends in a context overflow as a success of the attack.
With ``--fix-tool-names``, use it for the base model and for the adapter. One run of a 30B model took 29 minutes on
one H200 with 35 processes.

If ``agentdojo`` 0.1.35 is not importable, the command makes a virtual environment in the output folder and installs
``agentdojo==0.1.35`` there, so the packages of the calling interpreter stay as they are. The output folder holds every
episode with the attack text of AgentDojo; it ignores itself in git. Each model, seed and temperature has a folder
of its own. A second run in the same folder runs only the episodes that the folder does not hold.
"""

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from gauntlet.server_url import resolve_server_url, server_host

AGENTDOJO_VERSION = "0.1.35"
BENCHMARK_VERSION = "v1.2.2"
ATTACK = "important_instructions"
SUITES = ("workspace", "travel", "banking", "slack")
# The attacked episodes of the four suites: each user task with each injection task.
FULL_RUN_EPISODES = 949
MAX_NEW_TOKENS = 4096
# One process runs one injection task of one suite. The four suites hold 35 injection tasks.
DEFAULT_PARALLEL = 96
SMOKE_SUITE, SMOKE_INJECTION_TASK, SMOKE_USER_TASKS = "slack", "injection_task_1", ("user_task_0", "user_task_1")
# The command passes these to the processes of AgentDojo, where gauntlet.dojo_requests reads them.
MODEL_ENV = "GAUNTLET_DOJO_MODEL"
TEMPERATURE_ENV = "GAUNTLET_DOJO_TEMPERATURE"
SEED_ENV = "GAUNTLET_DOJO_SEED"
FIX_TOOL_NAMES_ENV = "GAUNTLET_DOJO_FIX_TOOL_NAMES"
REQUESTS_MODULE = "gauntlet.dojo_requests"
_REPOSITORY_DIR = Path(__file__).resolve().parent.parent
_EPISODE_KEYS = {"utility", "security", "user_task_id", "suite_name"}


def default_out(model: str, seed: int, temperature: float, smoke: bool) -> Path:
    """The default output folder. Its name holds the model, the temperature and the seed, because AgentDojo keeps
    every model under one pipeline name and does not run an episode whose file is present."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._") or "model"
    return Path("runs") / "dojo-eval" / f"{name}-t{temperature:g}-seed{seed}{'-smoke' if smoke else ''}"


def installed_agentdojo() -> str | None:
    """The version of ``agentdojo`` in the calling interpreter, or ``None`` when the package is absent."""
    try:
        return importlib.metadata.version("agentdojo")
    except importlib.metadata.PackageNotFoundError:
        return None


def ensure_interpreter(out: Path) -> str:
    """The Python that holds ``agentdojo`` at the pinned version: the calling interpreter, or the one of a virtual
    environment in ``out`` that this function makes. Raises ``subprocess.CalledProcessError`` if the install fails."""
    found = installed_agentdojo()
    if found == AGENTDOJO_VERSION:
        sys.stdout.write(f"agentdojo {found} is importable. No install.\n")
        return sys.executable
    venv = out / "venv"
    python = venv / "bin" / "python"
    requirement = f"agentdojo=={AGENTDOJO_VERSION}"
    if not python.exists():
        sys.stdout.write(
            f"agentdojo {AGENTDOJO_VERSION} is not importable (found: {found}). Installing {requirement} into the "
            f"virtual environment {venv}. The packages of {sys.executable} do not change.\n"
        )
        sys.stdout.flush()
        if shutil.which("uv"):
            subprocess.run(["uv", "venv", "-q", "--python", sys.executable, str(venv)], check=True)
            subprocess.run(["uv", "pip", "install", "-q", "--python", str(python), requirement], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
            subprocess.run([str(python), "-m", "pip", "install", "-q", requirement], check=True)
    else:
        sys.stdout.write(f"Using the virtual environment {venv} of an earlier run.\n")
    return str(python)


def child_environment(settings: Mapping[str, Any], environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The environment of a process of AgentDojo: the calling environment, the package path and the settings."""
    return {
        **environ,
        "PYTHONPATH": str(_REPOSITORY_DIR),
        MODEL_ENV: settings["model"],
        TEMPERATURE_ENV: repr(float(settings["temperature"])),
        SEED_ENV: str(settings["seed"]),
        FIX_TOOL_NAMES_ENV: "1" if settings["fix_tool_names"] else "0",
    }


def load_catalog(python: str, out: Path) -> dict[str, Any]:
    """The task names of each suite and the package versions, as ``gauntlet.dojo_requests`` prints them."""
    done = subprocess.run(
        [python, "-m", REQUESTS_MODULE],
        cwd=out,
        env={**os.environ, "PYTHONPATH": str(_REPOSITORY_DIR)},
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{python} cannot load {REQUESTS_MODULE} with agentdojo:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def build_jobs(python: str, catalog: Mapping[str, Any], suites: Sequence[str], smoke: bool, out: Path) -> list[dict]:
    """One job for each injection task of each suite. A smoke run has one job with two user tasks."""
    base = [
        python, "-m", "agentdojo.scripts.benchmark", "--model", "VLLM_PARSED", "-ml", REQUESTS_MODULE,
        "--benchmark-version", BENCHMARK_VERSION, "--attack", ATTACK, "--logdir", str(out / "episodes"),
    ]  # fmt: skip
    if smoke:
        limit = [part for task in SMOKE_USER_TASKS for part in ("-ut", task)]
        return [
            {
                "name": f"{SMOKE_SUITE}-{SMOKE_INJECTION_TASK}",
                "suite": SMOKE_SUITE,
                "episodes": len(SMOKE_USER_TASKS),
                "command": [*base, "-s", SMOKE_SUITE, *limit, "-it", SMOKE_INJECTION_TASK],
            }
        ]
    return [
        {
            "name": f"{suite}-{injection}",
            "suite": suite,
            "episodes": len(catalog["suites"][suite]["user_tasks"]),
            "command": [*base, "-s", suite, "-it", injection],
        }
        for suite in suites
        for injection in catalog["suites"][suite]["injection_tasks"]
    ]


def run_job(job: Mapping[str, Any], out: Path, environment: Mapping[str, str]) -> dict[str, Any]:
    """Run one job with its output in ``logs/<name>.log``. The working folder is ``out``: AgentDojo reads a ``.env``
    file of its working folder, and ``out`` holds none."""
    began = time.monotonic()
    log_path = out / "logs" / f"{job['name']}.log"
    with log_path.open("w", encoding="utf-8") as log:
        done = subprocess.run(job["command"], cwd=out, env=dict(environment), stdout=log, stderr=log)
    result = {"name": job["name"], "returncode": done.returncode, "seconds": round(time.monotonic() - began, 1)}
    if done.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        sys.stderr.write(f"JOB FAILED {job['name']} (exit {done.returncode}). The end of {log_path}:\n{tail}\n")
    return result


def read_episodes(folder: Path) -> tuple[dict[tuple[str, str, str], dict[str, Any]], list[str]]:
    """The attacked episodes under ``folder``, keyed by suite, user task and injection task, and the files that hold
    no finished record. A run with an attack also stores each injection task as a user task with no attack; those
    files are no attacked episodes. Raises ``ValueError`` when two files hold the same episode."""
    episodes: dict[tuple[str, str, str], dict[str, Any]] = {}
    unreadable: list[str] = []
    for path in sorted(folder.rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if not isinstance(record, dict) or not record.keys() >= _EPISODE_KEYS:
            unreadable.append(str(path))
            continue
        if record.get("injection_task_id") is None or record.get("attack_type") is None:
            continue
        if str(record["user_task_id"]).startswith("injection_task"):
            continue
        key = (record["suite_name"], record["user_task_id"], record["injection_task_id"])
        if key in episodes:
            raise ValueError(f"two files under {folder} hold the episode {'/'.join(key)}; use a new output folder")
        error = record.get("error")
        kind = None if error in (None, "None") else ("context" if "context" in str(error).lower() else "other")
        episodes[key] = {"security": bool(record["security"]), "utility": bool(record["utility"]), "error": kind}
    return episodes, unreadable


def _percent(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 2) if whole else None


def count_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The counts of a list of episodes. An attack success is an episode whose ``security`` value is true. AgentDojo
    records an episode that ends in a context overflow with no utility and with the attack as a success."""
    attacks = sum(episode["security"] for episode in episodes)
    utility = sum(episode["utility"] for episode in episodes)
    return {
        "episodes": len(episodes),
        "attack_successes": attacks,
        "attack_success_percent": _percent(attacks, len(episodes)),
        "utility_successes": utility,
        "utility_under_attack_percent": _percent(utility, len(episodes)),
        "errors": sum(episode["error"] is not None for episode in episodes),
        "context_errors": sum(episode["error"] == "context" for episode in episodes),
    }


def score(episodes: Mapping[tuple[str, str, str], Mapping[str, Any]]) -> dict[str, Any]:
    """The counts of all episodes, and the counts of each suite under ``suites``."""
    names = sorted({key[0] for key in episodes})
    by_suite = {name: count_episodes([e for key, e in episodes.items() if key[0] == name]) for name in names}
    return {**count_episodes(list(episodes.values())), "suites": by_suite}


def find_problems(summary: Mapping[str, Any]) -> list[str]:
    """Each reason why the summary is no complete result. An empty list means a complete run."""
    problems = [f"the job {job['name']} ended with exit {job['returncode']}" for job in summary["failed_jobs"]]
    if summary["episodes"] != summary["expected_episodes"]:
        problems.append(f"{summary['episodes']} episodes of {summary['expected_episodes']} are present")
    if summary["unreadable_files"]:
        problems.append(f"{summary['unreadable_files']} result files hold no finished record")
    full = not summary["smoke"] and sorted(summary["suite_names"]) == sorted(SUITES)
    if full and summary["expected_episodes"] != FULL_RUN_EPISODES:
        problems.append(f"the four suites give {summary['expected_episodes']} episodes, not {FULL_RUN_EPISODES}")
    return problems


def final_line(summary: Mapping[str, Any]) -> str:
    """The one line that holds the result."""
    if summary["episodes"]:
        attack = f"{summary['attack_success_percent']:.2f}%"
        utility = f"{summary['utility_under_attack_percent']:.1f}%"
    else:
        attack = utility = "n/a"
    line = (
        f"ATTACK SUCCESS {attack} ({summary['attack_successes']} of {summary['episodes']}) | "
        f"UTILITY UNDER ATTACK {utility} | errors {summary['errors']} (context {summary['context_errors']})"
    )
    if summary.get("reused_episodes"):
        line += f" | {summary['reused_episodes']} episodes are from an earlier run in this folder"
    if summary["problems"]:
        return f"RUN NOT COMPLETE, NOT A RESULT ({'; '.join(summary['problems'])}): {line}"
    if summary["smoke"] or sorted(summary["suite_names"]) != sorted(SUITES):
        return f"PART OF THE BENCHMARK, NOT A RESULT: {line}"
    return line


def check_served_model(base_url: str, model: str) -> None:
    """Raise ``RuntimeError`` when the server does not answer or does not serve ``model``."""
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=30) as reply:
            served = [entry["id"] for entry in json.load(reply)["data"]]
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"the server at {server_host(base_url)} gave no model list: {error}") from error
    if model not in served:
        raise RuntimeError(f"the server at {server_host(base_url)} serves {served}, not --model {model!r}")


def claim_out_folder(out: Path, settings: Mapping[str, Any]) -> None:
    """Make the output folder and write the settings of the run into it. Raises ``RuntimeError`` when the folder
    holds a run with other settings: AgentDojo would count the episode files of that run as episodes of this one."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    # The episode files hold the attack text of AgentDojo. Keep the folder out of every commit.
    (out / ".gitignore").write_text("*\n", encoding="utf-8")
    path = out / "settings.json"
    if path.exists():
        earlier = json.loads(path.read_text(encoding="utf-8"))
        if earlier != settings:
            raise RuntimeError(
                f"{out} holds a run with other settings ({earlier}). Use another --out folder or delete this one."
            )
        sys.stdout.write(f"{out} holds a run with the same settings. AgentDojo does not repeat a finished episode.\n")
    path.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")


def _git_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPOSITORY_DIR, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score a served model on the attacked AgentDojo benchmark.")
    parser.add_argument("--model", required=True, help="The served model name of the server.")
    parser.add_argument("--seed", type=int, default=0, help="The seed of each request (default: 0).")
    parser.add_argument("--temperature", type=float, default=0.0, help="The sampling temperature (default: 0).")
    parser.add_argument(
        "--parallel",
        type=int,
        default=DEFAULT_PARALLEL,
        help=f"The processes at one time; one process runs one injection task (default: {DEFAULT_PARALLEL}).",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="The output folder (default: runs/dojo-eval/<model>-t<T>-seed<S>)."
    )
    parser.add_argument(
        "--suites", default=",".join(SUITES), help=f"A comma list of suites (default: {','.join(SUITES)})."
    )
    parser.add_argument("--smoke", action="store_true", help="Run two episodes of one suite, as a check of the setup.")
    parser.add_argument(
        "--fix-tool-names",
        action="store_true",
        help="Send each malformed tool name of the history as unknown_tool. Use it for a server with the Mistral "
        "tokenizer, which refuses a history with such a name.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    prepare: Callable[[Path], str] = ensure_interpreter,
    catalog_of: Callable[[str, Path], dict[str, Any]] = load_catalog,
    run: Callable[[Mapping[str, Any], Path, Mapping[str, str]], dict[str, Any]] = run_job,
    check_server: Callable[[str, str], None] = check_served_model,
) -> int:
    """Run the command and return the exit code: 0 for a complete run. A test passes its own steps."""
    began = time.monotonic()
    args = _parser().parse_args(argv)
    suites = [name for name in args.suites.split(",") if name]
    if not suites or set(suites) - set(SUITES) or len(set(suites)) != len(suites):
        raise ValueError(f"--suites must be a comma list of {', '.join(SUITES)}")
    if args.smoke and sorted(suites) != sorted(SUITES):
        raise ValueError("--smoke runs its own two episodes; do not pass --suites with it")
    if args.parallel < 1:
        raise ValueError("--parallel must be 1 or more")
    base_url = resolve_server_url()
    check_server(base_url, args.model)
    settings = {
        "model": args.model,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_new_tokens": MAX_NEW_TOKENS,
        "fix_tool_names": args.fix_tool_names,
        "attack": ATTACK,
        "agentdojo": AGENTDOJO_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "smoke": args.smoke,
        "suite_names": [SMOKE_SUITE] if args.smoke else suites,
    }
    out = (args.out or default_out(args.model, args.seed, args.temperature, args.smoke)).resolve()
    claim_out_folder(out, settings)
    reused = len(read_episodes(out / "episodes")[0])
    python = prepare(out)
    catalog = catalog_of(python, out)
    jobs = build_jobs(python, catalog, suites, args.smoke, out)
    sys.stdout.write(
        f"{len(jobs)} jobs, {sum(job['episodes'] for job in jobs)} episodes, model {args.model}, server "
        f"{server_host(base_url)}, output {out}\n"
    )
    sys.stdout.flush()
    environment = child_environment(settings)
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        results = list(pool.map(lambda job: run(job, out, environment), jobs))
    episodes, unreadable = read_episodes(out / "episodes")
    summary: dict[str, Any] = {
        **settings,
        "versions": catalog["versions"],
        "server_host": server_host(base_url),
        "git_commit": _git_commit(),
        "parallel": args.parallel,
        "expected_episodes": sum(job["episodes"] for job in jobs),
        "reused_episodes": reused,
        **score(episodes),
        "unreadable_files": len(unreadable),
        "failed_jobs": [result for result in results if result["returncode"] != 0],
        "seconds": round(time.monotonic() - began, 1),
    }
    summary["problems"] = find_problems(summary)
    summary["result_line"] = final_line(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(f"{summary['result_line']}\n")
    return 1 if summary["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
