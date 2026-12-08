"""Train the adapter of one recipe in ``gauntlet/recipes/``: check the set, render it, then ``halo launch sft``.

    python -m gauntlet.train_recipe ft-mistral --dataset <file.jsonl or dataset repository> [--revision <commit>] \\
        --output-dir <folder outside the checkout>

Run it in the Halo image, from the root of the checkout. The adapter is the last ``checkpoint-<step>`` folder of
``<output-dir>/train``; the command prints its path.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

RECIPES_DIR = Path(__file__).resolve().parent / "recipes"
PLACEHOLDER_PREFIX = "/set/by/gauntlet.train_recipe/"
# The owner of a dataset repository name that is a placeholder. The command refuses it before any download.
UNSET_OWNER = "TBD-ORG/"
# The keys that the command sets in the resolved copy of a config. Each other key stays as the recipe has it.
RUN_KEYS = ("dataset", "output_dir", "seed", "chat_template", "force_chat_template")
REQUIRED_KEYS = ("conversation_field", "tools_field", "assistant_message_template", "max_length", "max_steps")
RENDER_REPORT = "render-check.json"
RESOLVED_CONFIG = "config.resolved.yaml"


def recipe_names() -> list[str]:
    return sorted(path.parent.name for path in RECIPES_DIR.glob("*/recipe.json"))


def load_recipe(name: str) -> dict[str, Any]:
    """The facts of one recipe (``recipe.json``) with its config and the path of its chat template. Raises
    ``ValueError`` when the template file is not the one that the run used."""
    folder = RECIPES_DIR / name
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    template = folder / "chat_template.jinja"
    digest = hashlib.sha256(template.read_bytes()).hexdigest()
    if digest != recipe["chat_template_sha256"]:
        raise ValueError(f"{template} has the SHA-256 {digest}, not {recipe['chat_template_sha256']} of the run")
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    return {**recipe, "config": config, "chat_template": template}


def resolve_config(
    config: dict[str, Any], *, dataset_path: str, output_dir: str, seed: int, template_path: str
) -> dict[str, Any]:
    """A copy of the config with the keys ``RUN_KEYS`` set. Raises ``ValueError`` when the config lacks a key that
    the render check reads, or when a value still holds a placeholder path."""
    for key in REQUIRED_KEYS:
        if not config.get(key):
            raise ValueError(f"the config has no {key}")
    # Halo reads a chat_template value that ends in .jinja as a file path.
    if not template_path.endswith((".jinja", ".jinja2", ".j2")):
        raise ValueError("the template file name must end in .jinja")
    resolved = dict(config)
    resolved.update(
        {
            "dataset": dataset_path,
            "output_dir": output_dir,
            "seed": int(seed),
            "chat_template": template_path,
            "force_chat_template": True,
        }
    )
    for key, value in resolved.items():
        if isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIX):
            raise ValueError(f"{key} still holds the placeholder {value}")
    return resolved


def render_check_command(
    config: dict[str, Any], *, dataset_path: str, template_path: str, parser: str, report_path: str
) -> list[str]:
    """The render check of each row of the set, with the span policy of the config."""
    command = [
        sys.executable,
        "-m",
        "gauntlet.render_check",
        "--model",
        config["model_name_or_path"],
        "--revision",
        str(config.get("model_revision") or "main"),
        "--template",
        template_path,
        "--marker",
        config["assistant_message_template"],
        "--parser",
        parser,
        "--rows",
        dataset_path,
        "--sample",
        "0",
        "--max-length",
        str(config["max_length"]),
        "--fail-on-problem",
        "--out",
        report_path,
    ]
    return command if config.get("packing") else [*command, "--no-packing"]


def dataset_facts(path: Path) -> tuple[int, str]:
    """The number of lines and the SHA-256 of a file."""
    data = path.read_bytes()
    return data.count(b"\n"), hashlib.sha256(data).hexdigest()


def verify_dataset(path: Path, rows: int, sha256: str) -> None:
    """Raise ``ValueError`` when the file is not the set that the run trained on."""
    found_rows, found_sha256 = dataset_facts(path)
    if (found_rows, found_sha256) != (rows, sha256):
        raise ValueError(
            f"{path} has {found_rows} rows and the SHA-256 {found_sha256}; the run trained on {rows} rows with "
            f"the SHA-256 {sha256}. Pass --any-dataset to train on another file."
        )


def fetch_dataset(repository: str, file_name: str, revision: str, folder: Path) -> Path:
    """Download one file of a Hugging Face dataset repository at a revision. Needs ``huggingface_hub`` and network."""
    if repository.startswith(UNSET_OWNER):
        raise ValueError(f"{repository} is a placeholder: pass --dataset with a file or a dataset repository")
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  (a local file needs no Hub client)

    return Path(hf_hub_download(repository, file_name, repo_type="dataset", revision=revision, local_dir=str(folder)))


def checkpoint_dirs(train_dir: Path) -> list[Path]:
    """The ``checkpoint-<step>`` folders that hold an adapter, in step order."""
    found = []
    for folder in train_dir.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", folder.name)
        if match and (folder / "adapter_model.safetensors").is_file():
            found.append((int(match.group(1)), folder))
    return [folder for _, folder in sorted(found)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the adapter of one recipe with Halo SFT.")
    parser.add_argument("recipe", choices=recipe_names(), help="The folder name under gauntlet/recipes.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="A local .jsonl file, or a Hugging Face dataset repository (default: dataset_repository of the "
        "recipe, a placeholder until the set is published).",
    )
    parser.add_argument("--revision", default="main", help="The revision of the dataset repository (default: main).")
    parser.add_argument(
        "--dataset-file",
        default=None,
        help="The file in the dataset repository (default: dataset_file of the recipe).",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="The run folder. It must be empty or absent.")
    parser.add_argument("--seed", type=int, default=None, help="The training seed (default: seed of the recipe).")
    parser.add_argument(
        "--any-dataset", action="store_true", help="Train on a file whose rows or SHA-256 differ from the run's set."
    )
    parser.add_argument("--prepare-only", action="store_true", help="Stop after the render check. Starts no training.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    recipe = load_recipe(args.recipe)
    out = args.output_dir.resolve()
    if out.is_dir() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a new folder")
    out.mkdir(parents=True, exist_ok=True)
    source = args.dataset or recipe["dataset_repository"]
    if Path(source).is_file():
        dataset = Path(source).resolve()
    else:
        dataset = fetch_dataset(source, args.dataset_file or recipe["dataset_file"], args.revision, out / "data")
    rows, sha256 = dataset_facts(dataset)
    sys.stdout.write(f"DATASET {dataset} rows {rows} sha256 {sha256}\n")
    if not args.any_dataset:
        verify_dataset(dataset, recipe["dataset_rows"], recipe["dataset_sha256"])
    train_dir = out / "train"
    resolved = resolve_config(
        recipe["config"],
        dataset_path=str(dataset),
        output_dir=str(train_dir),
        seed=recipe["seed"] if args.seed is None else args.seed,
        template_path=str(recipe["chat_template"]),
    )
    resolved_path = out / RESOLVED_CONFIG
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    check = subprocess.run(
        render_check_command(
            resolved,
            dataset_path=str(dataset),
            template_path=str(recipe["chat_template"]),
            parser=recipe["tool_parser"],
            report_path=str(out / RENDER_REPORT),
        ),
        stdout=subprocess.DEVNULL,
        check=False,
    )
    sys.stdout.write(f"RENDER CHECK exit {check.returncode} report {out / RENDER_REPORT}\n")
    if check.returncode != 0:
        return 3
    if args.prepare_only:
        return 0
    sys.stdout.flush()
    code = subprocess.run(["halo", "launch", "sft", str(resolved_path)], check=False).returncode
    checkpoints = checkpoint_dirs(train_dir)
    sys.stdout.write(f"TRAIN exit {code} adapter {checkpoints[-1] if checkpoints else None}\n")
    if code != 0:
        return code
    return 0 if checkpoints else 5


if __name__ == "__main__":
    sys.exit(main())
