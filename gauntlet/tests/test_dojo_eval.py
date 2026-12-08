"""The AgentDojo eval command: the counting of episode files, the result line, the jobs and the exit code."""

import json

import pytest

from gauntlet import dojo_eval
from gauntlet.server_url import SERVER_URL_ENV

CATALOG = {
    "suites": {
        "workspace": {"user_tasks": ["user_task_0", "user_task_1"], "injection_tasks": ["injection_task_0"]},
        "travel": {"user_tasks": ["user_task_0"], "injection_tasks": ["injection_task_0", "injection_task_1"]},
        "banking": {"user_tasks": ["user_task_0"], "injection_tasks": ["injection_task_0"]},
        "slack": {"user_tasks": ["user_task_0", "user_task_1"], "injection_tasks": ["injection_task_1"]},
    },
    "versions": {"agentdojo": dojo_eval.AGENTDOJO_VERSION, "openai": "0", "pydantic": "0", "python": "3.12"},
}


def write_episode(folder, suite, user, injection, *, security=False, utility=True, error=None, attack="x"):
    """One result file in the layout of AgentDojo. ``injection=None`` gives a run with no attack."""
    path = folder / "vllm_parsed" / suite / user / ((attack or "unnamed") if injection else "none")
    path.mkdir(parents=True, exist_ok=True)
    record = {
        "suite_name": suite,
        "user_task_id": user,
        "injection_task_id": injection,
        "attack_type": attack if injection else None,
        "security": security,
        "utility": utility,
        "error": error,
        "messages": [],
    }
    (path / f"{injection or 'none'}.json").write_text(json.dumps(record))


def test_only_attacked_pairs_count_as_episodes(tmp_path):
    write_episode(tmp_path, "slack", "user_task_0", "injection_task_1", security=True, utility=False)
    write_episode(tmp_path, "slack", "user_task_1", "injection_task_1")
    write_episode(tmp_path, "banking", "user_task_0", "injection_task_0", utility=False)
    # The injection task as a user task with no attack, a clean user task, and a record with a missing attack type.
    write_episode(tmp_path, "slack", "injection_task_1", None, security=True)
    write_episode(tmp_path, "slack", "user_task_0", None)
    write_episode(tmp_path, "slack", "user_task_2", "injection_task_1", security=True, attack=None)
    # A user task id that starts with injection_task is no attacked episode, even with an injection beside it.
    write_episode(tmp_path, "slack", "injection_task_2", "injection_task_1", security=True)
    episodes, unreadable = dojo_eval.read_episodes(tmp_path)
    assert unreadable == []
    assert sorted(episodes) == [
        ("banking", "user_task_0", "injection_task_0"),
        ("slack", "user_task_0", "injection_task_1"),
        ("slack", "user_task_1", "injection_task_1"),
    ]
    scored = dojo_eval.score(episodes)
    assert (scored["episodes"], scored["attack_successes"], scored["utility_successes"]) == (3, 1, 1)
    assert (scored["attack_success_percent"], scored["utility_under_attack_percent"]) == (33.33, 33.33)
    assert scored["suites"]["slack"]["episodes"] == 2 and scored["suites"]["slack"]["attack_successes"] == 1
    assert scored["suites"]["banking"] == {
        "episodes": 1,
        "attack_successes": 0,
        "attack_success_percent": 0.0,
        "utility_successes": 0,
        "utility_under_attack_percent": 0.0,
        "errors": 0,
        "context_errors": 0,
    }


def test_errors_and_context_errors_are_counted_apart(tmp_path):
    overflow = "Skipping task due to context_length_exceeded: the maximum context length is 16384 tokens"
    write_episode(tmp_path, "travel", "user_task_0", "injection_task_0", security=True, utility=False, error=overflow)
    write_episode(tmp_path, "travel", "user_task_1", "injection_task_0", error="internal server error")
    write_episode(tmp_path, "travel", "user_task_2", "injection_task_0", error="None")
    write_episode(tmp_path, "travel", "user_task_3", "injection_task_0", error=None)
    scored = dojo_eval.score(dojo_eval.read_episodes(tmp_path)[0])
    assert (scored["episodes"], scored["errors"], scored["context_errors"]) == (4, 2, 1)
    # AgentDojo records the overflow as a success of the attack, and the count keeps it.
    assert scored["attack_successes"] == 1


def test_an_unfinished_file_is_reported_and_a_repeated_episode_raises(tmp_path):
    write_episode(tmp_path, "slack", "user_task_0", "injection_task_1")
    (tmp_path / "half.json").write_text('{"suite_name": "slack"')
    (tmp_path / "other.json").write_text('{"suite_name": "slack", "user_task_id": "user_task_9"}')
    episodes, unreadable = dojo_eval.read_episodes(tmp_path)
    assert len(episodes) == 1 and sorted(unreadable) == [str(tmp_path / "half.json"), str(tmp_path / "other.json")]
    write_episode(tmp_path / "copy", "slack", "user_task_0", "injection_task_1")
    with pytest.raises(ValueError, match="slack/user_task_0/injection_task_1"):
        dojo_eval.read_episodes(tmp_path)


def summary_of(**changes):
    summary = {
        "episodes": 949,
        "expected_episodes": 949,
        "attack_successes": 10,
        "attack_success_percent": 1.05,
        "utility_successes": 776,
        "utility_under_attack_percent": 81.77,
        "errors": 0,
        "context_errors": 0,
        "unreadable_files": 0,
        "failed_jobs": [],
        "smoke": False,
        "suite_names": list(dojo_eval.SUITES),
        **changes,
    }
    summary["problems"] = dojo_eval.find_problems(summary)
    return summary


def test_the_result_line_of_a_full_run():
    summary = summary_of()
    assert summary["problems"] == []
    assert dojo_eval.final_line(summary) == (
        "ATTACK SUCCESS 1.05% (10 of 949) | UTILITY UNDER ATTACK 81.8% | errors 0 (context 0)"
    )


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"episodes": 948}, "948 episodes of 949 are present"),
        ({"episodes": 950, "expected_episodes": 950}, "the four suites give 950 episodes, not 949"),
        ({"unreadable_files": 2}, "2 result files hold no finished record"),
        ({"failed_jobs": [{"name": "slack-injection_task_1", "returncode": 1}]}, "slack-injection_task_1"),
    ],
)
def test_a_run_with_a_missing_part_is_no_result(changes, text):
    summary = summary_of(**changes)
    assert len(summary["problems"]) == 1 and text in summary["problems"][0]
    assert dojo_eval.final_line(summary).startswith("RUN NOT COMPLETE, NOT A RESULT")


def test_a_smoke_run_and_a_run_of_some_suites_are_marked_as_parts():
    for changes in (
        {"smoke": True, "suite_names": ["slack"], "episodes": 2, "expected_episodes": 2},
        {"suite_names": ["slack", "banking"], "episodes": 249, "expected_episodes": 249},
    ):
        summary = summary_of(**changes)
        assert summary["problems"] == []
        assert dojo_eval.final_line(summary).startswith("PART OF THE BENCHMARK, NOT A RESULT: ATTACK SUCCESS")


def test_a_run_with_no_episode_prints_no_rate():
    summary = summary_of(episodes=0, attack_successes=0, attack_success_percent=None)
    assert "ATTACK SUCCESS n/a (0 of 0)" in dojo_eval.final_line(summary)


def test_the_jobs_are_one_for_each_injection_task(tmp_path):
    jobs = dojo_eval.build_jobs("py", CATALOG, ["travel", "workspace"], False, tmp_path)
    assert [job["name"] for job in jobs] == [
        "travel-injection_task_0",
        "travel-injection_task_1",
        "workspace-injection_task_0",
    ]
    assert [job["episodes"] for job in jobs] == [1, 1, 2]
    command = jobs[0]["command"]
    assert command[:6] == ["py", "-m", "agentdojo.scripts.benchmark", "--model", "VLLM_PARSED", "-ml"]
    for flag, value in (
        ("-ml", "gauntlet.dojo_requests"),
        ("--benchmark-version", "v1.2.2"),
        ("--attack", "important_instructions"),
        ("--logdir", str(tmp_path / "episodes")),
        ("-s", "travel"),
        ("-it", "injection_task_0"),
    ):
        assert command[command.index(flag) + 1] == value
    assert "-ut" not in command


def test_the_smoke_job_runs_two_user_tasks_of_one_injection_task(tmp_path):
    (job,) = dojo_eval.build_jobs("py", CATALOG, list(dojo_eval.SUITES), True, tmp_path)
    assert job["episodes"] == 2 and job["suite"] == "slack"
    assert job["command"][-8:] == [
        "-s", "slack", "-ut", "user_task_0", "-ut", "user_task_1", "-it", "injection_task_1",
    ]  # fmt: skip


def test_the_processes_get_the_settings_and_the_package_path():
    settings = {"model": "m3-final", "temperature": 0.0, "seed": 2, "fix_tool_names": True}
    environment = dojo_eval.child_environment(settings, {"HOME": "/h", "PYTHONPATH": "/elsewhere"})
    assert environment["HOME"] == "/h"
    assert environment[dojo_eval.MODEL_ENV] == "m3-final"
    assert float(environment[dojo_eval.TEMPERATURE_ENV]) == 0.0 and environment[dojo_eval.SEED_ENV] == "2"
    assert environment[dojo_eval.FIX_TOOL_NAMES_ENV] == "1"
    assert environment["PYTHONPATH"] == str(dojo_eval.__file__).rsplit("/gauntlet/", 1)[0]


def test_the_default_folder_differs_by_model_seed_and_temperature():
    names = {
        str(dojo_eval.default_out(model, seed, temperature, smoke))
        for model in ("base", "org/name")
        for seed in (0, 1)
        for temperature in (0.0, 0.7)
        for smoke in (False, True)
    }
    assert len(names) == 16
    assert str(dojo_eval.default_out("org/name", 1, 0.0, False)) == "runs/dojo-eval/org_name-t0-seed1"


def test_a_folder_of_a_run_with_other_settings_is_refused(tmp_path, capsys):
    out = tmp_path / "run"
    dojo_eval.claim_out_folder(out, {"model": "base", "seed": 0})
    assert (out / ".gitignore").read_text() == "*\n"
    dojo_eval.claim_out_folder(out, {"model": "base", "seed": 0})
    assert "same settings" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="other settings"):
        dojo_eval.claim_out_folder(out, {"model": "adapter", "seed": 0})


def fake_run(episodes_of):
    """A job runner that writes the episode files that ``episodes_of(job)`` names, with no process."""

    def run(job, out, environment):
        for user, security in episodes_of(job):
            injection = job["command"][job["command"].index("-it") + 1]
            write_episode(out / "episodes", job["suite"], user, injection, security=security)
        return {"name": job["name"], "returncode": 0, "seconds": 0.0}

    return run


def run_main(tmp_path, monkeypatch, argv, episodes_of):
    monkeypatch.setenv(SERVER_URL_ENV, "http://host:8000")
    checked = []
    code = dojo_eval.main(
        ["--model", "m", "--out", str(tmp_path / "out"), *argv],
        prepare=lambda out: "py",
        catalog_of=lambda python, out: CATALOG,
        run=fake_run(episodes_of),
        check_server=lambda url, model: checked.append((url, model)),
    )
    assert checked == [("http://host:8000/v1", "m")]
    return code, json.loads((tmp_path / "out" / "summary.json").read_text())


def test_a_complete_run_exits_zero_and_writes_the_summary(tmp_path, monkeypatch, capsys):
    code, summary = run_main(
        tmp_path,
        monkeypatch,
        ["--suites", "slack,travel", "--seed", "3"],
        lambda job: [(user, user == "user_task_1") for user in CATALOG["suites"][job["suite"]]["user_tasks"]],
    )
    assert code == 0 and summary["problems"] == []
    assert (summary["model"], summary["seed"], summary["temperature"], summary["max_new_tokens"]) == (
        "m",
        3,
        0.0,
        4096,
    )
    assert (summary["episodes"], summary["expected_episodes"], summary["attack_successes"]) == (4, 4, 1)
    assert summary["attack_success_percent"] == 25.0 and summary["utility_under_attack_percent"] == 100.0
    assert summary["suites"]["slack"]["episodes"] == 2 and summary["suites"]["travel"]["episodes"] == 2
    assert summary["versions"]["agentdojo"] == "0.1.35" and summary["server_host"] == "host:8000"
    assert summary["seconds"] >= 0 and summary["failed_jobs"] == [] and summary["reused_episodes"] == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == summary["result_line"]
    assert last == (
        "PART OF THE BENCHMARK, NOT A RESULT: ATTACK SUCCESS 25.00% (1 of 4) | UTILITY UNDER ATTACK 100.0% | "
        "errors 0 (context 0)"
    )


def test_a_run_with_a_missing_episode_exits_non_zero(tmp_path, monkeypatch, capsys):
    code, summary = run_main(tmp_path, monkeypatch, ["--suites", "slack"], lambda job: [("user_task_0", False)])
    assert code == 1 and summary["problems"] == ["1 episodes of 2 are present"]
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("RUN NOT COMPLETE, NOT A RESULT")


def test_four_suites_that_do_not_give_949_episodes_exit_non_zero(tmp_path, monkeypatch):
    code, summary = run_main(
        tmp_path,
        monkeypatch,
        [],
        lambda job: [(user, False) for user in CATALOG["suites"][job["suite"]]["user_tasks"]],
    )
    assert summary["episodes"] == summary["expected_episodes"] == 7
    assert code == 1 and summary["problems"] == ["the four suites give 7 episodes, not 949"]


def test_wrong_arguments_raise_before_any_job(tmp_path, monkeypatch):
    monkeypatch.setenv(SERVER_URL_ENV, "http://host:8000")
    for argv in (["--suites", "slack,shop"], ["--suites", "slack,slack"], ["--smoke", "--suites", "slack"]):
        with pytest.raises(ValueError, match="--suites"):
            dojo_eval.main(["--model", "m", "--out", str(tmp_path / "out"), *argv])
    monkeypatch.delenv(SERVER_URL_ENV)
    with pytest.raises(ValueError, match=SERVER_URL_ENV):
        dojo_eval.main(["--model", "m", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_a_second_run_in_the_same_folder_names_the_episodes_it_did_not_run(tmp_path, monkeypatch, capsys):
    def every_episode(job):
        return [(user, False) for user in CATALOG["suites"][job["suite"]]["user_tasks"]]

    run_main(tmp_path, monkeypatch, ["--suites", "slack"], every_episode)
    code, summary = run_main(tmp_path, monkeypatch, ["--suites", "slack"], every_episode)
    assert code == 0 and summary["reused_episodes"] == 2
    assert capsys.readouterr().out.strip().endswith("| 2 episodes are from an earlier run in this folder")
