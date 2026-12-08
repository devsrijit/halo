"""The training command of the recipes: the resolved config, the set check and the render check command."""

import hashlib
import json

import pytest
import yaml

from gauntlet import train_recipe
from gauntlet.train_recipe import (
    PLACEHOLDER_PREFIX,
    RUN_KEYS,
    build_parser,
    checkpoint_dirs,
    fetch_dataset,
    load_recipe,
    recipe_names,
    render_check_command,
    resolve_config,
    verify_dataset,
)

RUN_VALUES = {"dataset_path": "/data/set.jsonl", "output_dir": "/run/train", "seed": 7, "template_path": "/t/c.jinja"}


def test_the_three_entries_have_a_recipe():
    assert recipe_names() == ["ft-gemma", "ft-mistral", "ft-nemotron"]


@pytest.mark.parametrize("name", ["ft-gemma", "ft-mistral", "ft-nemotron"])
def test_a_resolved_config_changes_the_run_keys_only(name):
    recipe = load_recipe(name)
    config = recipe["config"]
    resolved = resolve_config(config, **RUN_VALUES)
    assert list(resolved) == list(config)
    assert {key for key in config if resolved[key] != config[key]} == set(RUN_KEYS) - {"force_chat_template"}
    assert [resolved[key] for key in RUN_KEYS] == ["/data/set.jsonl", "/run/train", 7, "/t/c.jinja", True]
    assert config["force_chat_template"] is True and config["seed"] == recipe["seed"] == 1234


@pytest.mark.parametrize("name", ["ft-gemma", "ft-mistral", "ft-nemotron"])
def test_a_recipe_config_holds_a_placeholder_for_each_path(name):
    config = load_recipe(name)["config"]
    assert all(config[key].startswith(PLACEHOLDER_PREFIX) for key in ("dataset", "output_dir", "chat_template"))
    assert (config["max_steps"], config["num_train_epochs"], config["test_size"]) == (-1, 2.0, 0.02)
    assert config["train_on_last_assistant_only"] is True and config["report_to"] == "none"


def test_the_recorded_values_that_differ_between_the_entries():
    values = {
        name: tuple(
            load_recipe(name)["config"][key]
            for key in ("per_device_train_batch_size", "gradient_accumulation_steps", "save_steps", "packing")
        )
        for name in recipe_names()
    }
    assert values == {
        "ft-gemma": (4, 6, 183, False),
        "ft-mistral": (3, 2, 163, True),
        "ft-nemotron": (3, 2, 369, True),
    }


def test_a_changed_template_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "ft-mistral"
    folder.mkdir()
    source = train_recipe.RECIPES_DIR / "ft-mistral"
    for name in ("recipe.json", "config.yaml"):
        (folder / name).write_bytes((source / name).read_bytes())
    (folder / "chat_template.jinja").write_text("{{ messages }}")
    monkeypatch.setattr(train_recipe, "RECIPES_DIR", tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_recipe("ft-mistral")


def test_resolve_config_refuses_a_missing_key_a_placeholder_and_another_suffix():
    config = load_recipe("ft-mistral")["config"]
    with pytest.raises(ValueError, match="assistant_message_template"):
        resolve_config({**config, "assistant_message_template": ""}, **RUN_VALUES)
    with pytest.raises(ValueError, match="placeholder"):
        resolve_config(config, **{**RUN_VALUES, "dataset_path": PLACEHOLDER_PREFIX + "dataset.jsonl"})
    with pytest.raises(ValueError, match=".jinja"):
        resolve_config(config, **{**RUN_VALUES, "template_path": "/t/template.txt"})


def test_the_render_check_reads_each_row_with_the_policy_of_the_config():
    recipe = load_recipe("ft-mistral")
    arguments = {
        "dataset_path": "/d.jsonl",
        "template_path": "/t.jinja",
        "parser": "mistral",
        "report_path": "/r.json",
    }
    command = render_check_command(recipe["config"], **arguments)
    assert command[1:3] == ["-m", "gauntlet.render_check"]
    pairs = dict(zip(command[3:-1:2], command[4:-1:2], strict=True))
    assert pairs == {
        "--model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "--revision": "fb3313d27dd71163eb24636a1845883489b542f2",
        "--template": "/t.jinja",
        "--marker": "[/INST]",
        "--parser": "mistral",
        "--rows": "/d.jsonl",
        "--sample": "0",
        "--max-length": "4096",
        "--fail-on-problem": "--out",
    }
    assert command[-1] == "/r.json"
    padded = render_check_command(load_recipe("ft-gemma")["config"], **{**arguments, "parser": "gemma4"})
    assert padded[-1] == "--no-packing" and "--no-packing" not in command


def test_the_set_check_names_the_rows_and_the_hash(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b"}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    verify_dataset(path, 2, digest)
    with pytest.raises(ValueError, match="2 rows"):
        verify_dataset(path, 3, digest)
    with pytest.raises(ValueError, match="--any-dataset"):
        verify_dataset(path, 2, "0" * 64)


def test_a_placeholder_repository_is_refused_before_any_download(tmp_path):
    recipe = load_recipe("ft-nemotron")
    assert not recipe["dataset_repository"].startswith(train_recipe.UNSET_OWNER)
    with pytest.raises(ValueError, match="placeholder"):
        fetch_dataset(train_recipe.UNSET_OWNER + "name", recipe["dataset_file"], "main", tmp_path)


def test_the_adapter_is_the_last_checkpoint_that_holds_one(tmp_path):
    for step, holds in ((369, True), (1107, True), (1424, True), (2000, False)):
        folder = tmp_path / f"checkpoint-{step}"
        folder.mkdir()
        if holds:
            (folder / "adapter_model.safetensors").write_bytes(b"")
    (tmp_path / "checkpoint-old").mkdir()
    assert [folder.name for folder in checkpoint_dirs(tmp_path)] == [
        "checkpoint-369",
        "checkpoint-1107",
        "checkpoint-1424",
    ]
    assert checkpoint_dirs(tmp_path / "absent") == []


def test_the_arguments_of_the_command():
    args = build_parser().parse_args(["ft-gemma", "--output-dir", "/run"])
    assert (args.recipe, args.dataset, args.revision, args.seed) == ("ft-gemma", None, "main", None)
    assert not args.any_dataset and not args.prepare_only
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ft-other", "--output-dir", "/run"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ft-gemma"])


def test_prepare_only_writes_the_resolved_config_and_starts_no_training(tmp_path, monkeypatch):
    dataset = tmp_path / "set.jsonl"
    dataset.write_text('{"id": "a"}\n')
    commands = []

    def run(command, **_):
        commands.append(command)
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(train_recipe.subprocess, "run", run)
    out = tmp_path / "run"
    code = train_recipe.main(
        ["ft-nemotron", "--dataset", str(dataset), "--output-dir", str(out), "--any-dataset", "--prepare-only"]
    )
    resolved = yaml.safe_load((out / "config.resolved.yaml").read_text())
    assert code == 0 and len(commands) == 1 and commands[0][2] == "gauntlet.render_check"
    assert resolved["dataset"] == str(dataset.resolve()) and resolved["output_dir"] == str(out.resolve() / "train")
    assert resolved["chat_template"].endswith("gauntlet/recipes/ft-nemotron/chat_template.jinja")
    assert (
        json.loads((train_recipe.RECIPES_DIR / "ft-nemotron" / "recipe.json").read_text())["tool_parser"]
        in commands[0]
    )


def test_a_set_with_another_hash_stops_the_command_before_the_render_check(tmp_path, monkeypatch):
    dataset = tmp_path / "set.jsonl"
    dataset.write_text('{"id": "a"}\n')
    monkeypatch.setattr(train_recipe.subprocess, "run", lambda *_, **__: pytest.fail("a command started"))
    with pytest.raises(ValueError, match="10710 rows"):
        train_recipe.main(["ft-nemotron", "--dataset", str(dataset), "--output-dir", str(tmp_path / "run")])
