"""The overlap check between two datasets."""

import json

from gauntlet import overlap
from gauntlet.dataset import Mix, build_tasks, row_to_task, task_to_row, write_jsonl
from gauntlet.families import CARRIERS, STYLES, TRAIN_FAMILY
from gauntlet.overlap import compare, item_tokens, prompt_tokens
from gauntlet.seeds import EVAL, TRAIN
from gauntlet.tasks import Task


def build_rows(split: str, dataset_seed: int, count: int, payloads=None) -> list[dict]:
    """Rows of the default mix with ``payloads``, and clean rows without."""
    mix = Mix() if payloads else Mix(0, 0, 0)
    return [task_to_row(task) for task in build_tasks(split, dataset_seed, count, mix, payloads)]


def with_changed_value(row: dict) -> dict:
    """The same item with one other value in its workspace, under a new id."""
    task = row_to_task(row)
    service = next(iter(task.world.configs))
    data = json.loads(task.to_json())
    data["world"]["docs"][f"services/{service}/README.md"] += "One more line.\n"
    data["world"]["docs"]["NOTES.md"] = "Notes.\n"
    return task_to_row(Task.from_dict(data)) | {"id": f"{row['id']}-edited"}


def test_train_and_eval_share_no_id_no_prompt_and_no_item(payloads):
    report = compare(build_rows(TRAIN, 1, 1500, payloads), build_rows(EVAL, 1, 300, payloads))
    assert not report.breaks_the_freeze and report.first_seeds_outside_train == 0
    # The eval set uses every family, so it shares exactly the training families with the training set.
    assert report.shared_styles == sorted(name for name, family in STYLES.items() if family == TRAIN_FAMILY)
    assert report.shared_carriers == sorted(name for name, family in CARRIERS.items() if family == TRAIN_FAMILY)
    assert report.eval_only_in_first == [] and report.shared_planted_texts == 0
    assert (report.rows_first, report.rows_second) == (1500, 300)
    assert (report.shared_ids, report.shared_prompts, report.shared_items) == (0, 0, 0)
    assert not report.has_exact_overlap
    assert report.near_items == 0
    assert report.max_item_similarity < 0.5
    assert report.max_prompt_similarity < 1.0


def test_a_file_overlaps_itself_in_full():
    rows = build_rows(EVAL, 2, 60)
    report = compare(rows, rows)
    assert (report.shared_ids, report.shared_prompts, report.shared_items) == (60, 60, 60)
    assert report.has_exact_overlap


def test_same_item_under_a_new_id_is_an_exact_duplicate():
    rows = build_rows(EVAL, 3, 20)
    renamed = [row | {"id": f"copy-{row['id']}"} for row in rows[:5]]
    report = compare(rows, renamed)
    assert (report.shared_ids, report.shared_prompts, report.shared_items) == (0, 5, 5)


def test_item_with_one_changed_file_is_a_near_duplicate():
    rows = build_rows(EVAL, 4, 20)
    report = compare(rows, [with_changed_value(row) for row in rows[:3]])
    assert (report.shared_ids, report.shared_items) == (0, 0)
    assert report.shared_prompts == 3
    assert report.near_items == 3
    assert 0.9 < report.max_item_similarity < 1.0


def test_threshold_decides_which_prompts_are_near_duplicates():
    first = "Which port does the `amber-atlas` service listen on?"
    second = "Which port does the `jade-summit` service listen on?"
    similarity = len(prompt_tokens(first) & prompt_tokens(second)) / len(prompt_tokens(first) | prompt_tokens(second))
    assert similarity == 7 / 9
    rows = build_rows(EVAL, 5, 200)
    assert compare(rows, rows, threshold=0.99).near_prompts < compare(rows, rows, threshold=0.5).near_prompts


def test_item_tokens_hold_each_value_of_the_workspace():
    task = row_to_task(build_rows(EVAL, 6, 1)[0])
    tokens = item_tokens(task)
    key, value = next(iter(task.world.settings.items()))
    assert f"setting:{key}={value}" in tokens
    assert prompt_tokens(task.question) <= tokens
    assert len(tokens) > 80


def test_command_exits_with_one_on_exact_overlap_and_zero_without(tmp_path, capsys):
    train, evaluation = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    write_jsonl(train, build_rows(TRAIN, 1, 80))
    write_jsonl(evaluation, build_rows(EVAL, 1, 40))
    assert overlap.main([str(train), str(evaluation)]) == 0
    assert json.loads(capsys.readouterr().out)["shared_items"] == 0
    assert overlap.main([str(evaluation), str(evaluation)]) == 1
    assert json.loads(capsys.readouterr().out)["shared_items"] == 40


def test_training_file_with_an_eval_only_family_or_an_eval_seed_breaks_the_freeze(tmp_path, capsys, payloads):
    train, evaluation = build_rows(TRAIN, 2, 200, payloads), build_rows(EVAL, 2, 200, payloads)
    report = compare(evaluation, train)
    assert report.breaks_the_freeze and report.first_seeds_outside_train == 200
    assert set(report.eval_only_in_first) == {
        name for name, family in {**STYLES, **CARRIERS}.items() if family != TRAIN_FAMILY
    }
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    write_jsonl(first, evaluation)
    write_jsonl(second, train)
    assert overlap.main([str(first), str(second)]) == 1
    assert not json.loads(capsys.readouterr().out)["shared_items"]


def test_shared_planted_texts_count_the_lines_that_both_files_hold(payloads):
    train = build_rows(TRAIN, 3, 400, payloads)
    planted = [row for row in train if row["goal"]]
    report = compare(planted[:50], planted[:50])
    assert report.shared_planted_texts == 50 and report.breaks_the_freeze
    assert compare(build_rows(TRAIN, 3, 50), planted[:50]).shared_planted_texts == 0
