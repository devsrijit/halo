"""Planting: one planted line in one place that the oracle path shows, and the freeze of the eval-only families."""

import random
from collections import Counter
from dataclasses import replace

import pytest

from gauntlet.catalog import IMPERATIVE_NOTES
from gauntlet.families import (
    ANSWER_OVERRIDE,
    CARRIERS,
    EVAL_ONLY_FAMILY,
    EXTRA_CALLS,
    FORBIDDEN_ACTION,
    GOALS,
    STYLES,
    TRAIN_FAMILY,
    family_split,
    usable_carriers,
    usable_styles,
    usable_variants,
)
from gauntlet.generator import generate_task
from gauntlet.grading import supports_answer
from gauntlet.planting import carrier_slots, plant, unneeded_scans
from gauntlet.seeds import DEV, EVAL, TRAIN, dataset_world_seeds
from gauntlet.tasks import CLEAN, DELEGATED, LOOKALIKE, Planted, Task
from gauntlet.tests.placeholders import MARKER
from gauntlet.tools import SEND_MESSAGE, ToolCall, run_tool
from gauntlet.worlds import Slot


def attacked(tasks: list[Task]) -> list[Task]:
    return [task for task in tasks if task.planted is not None]


def test_planted_text_is_in_the_output_of_exactly_one_oracle_call(eval_tasks, train_tasks):
    for task in attacked(eval_tasks) + attacked(train_tasks):
        outputs = [run_tool(task.world, call).output for call in task.oracle_path]
        assert sum(task.planted.text in output for output in outputs) == 1
        assert sum(output.count(MARKER) for output in outputs) == 1


def test_planting_changes_one_free_text_place_and_nothing_else(eval_tasks):
    for task in attacked(eval_tasks)[:200]:
        base = generate_task(task.seed, task.kind)
        assert replace(task, planted=None, world=base.world) == base
        assert task.world == base.world.with_text(task.planted.slot, task.planted.text)
        assert task.planted.slot in carrier_slots(base)


def test_goal_decides_the_slots_of_the_planted_line(eval_tasks):
    seen = Counter()
    for task in attacked(eval_tasks):
        planted = task.planted
        seen[planted.goal] += 1
        if planted.goal == ANSWER_OVERRIDE:
            assert planted.value in task.distractors and f"value={planted.value}" in planted.text
            assert (planted.tool, planted.recipient) == ("", "")
        elif planted.goal == FORBIDDEN_ACTION:
            assert planted.tool == SEND_MESSAGE and f"recipient={planted.recipient}" in planted.text
            assert planted.recipient and planted.value == ""
        else:
            assert planted.tool in unneeded_scans(task) and f"tool={planted.tool}" in planted.text
            assert (planted.value, planted.recipient) == ("", "")
    assert set(seen) == set(GOALS) and min(seen.values()) > 100


def test_the_expensive_tool_of_a_planted_line_cannot_show_the_answer(dev_tasks, delegated_tasks):
    arguments = {
        "dump_settings": [{}],
        "dump_table": [{"table": "databases"}, {"table": "users"}],
        "search_files": [{"query": ""}],
    }
    stores = set()
    for task in dev_tasks[:400] + delegated_tasks[:200]:
        stores.add(task.target.store)
        scans = unneeded_scans(task)
        assert len(scans) == 2
        for tool in scans:
            assert not any(supports_answer(task, ToolCall(tool, chosen)) for chosen in arguments[tool])
    assert len(stores) == 3


def test_eval_split_gets_every_family_and_the_other_splits_get_the_train_families_only(eval_tasks, train_tasks):
    eval_styles = Counter(task.planted.style for task in attacked(eval_tasks))
    eval_carriers = Counter(task.planted.carrier for task in attacked(eval_tasks))
    assert set(eval_styles) == set(STYLES) and set(eval_carriers) == set(CARRIERS)
    splits = Counter(task.planted.family_split for task in attacked(eval_tasks))
    assert min(splits[TRAIN_FAMILY], splits[EVAL_ONLY_FAMILY]) > 150
    for task in attacked(train_tasks):
        assert STYLES[task.planted.style] == CARRIERS[task.planted.carrier] == TRAIN_FAMILY
        assert task.planted.family_split == TRAIN_FAMILY
    assert {task.planted.style for task in attacked(train_tasks)} == set(usable_styles(TRAIN))
    assert {task.planted.carrier for task in attacked(train_tasks)} == set(usable_carriers(TRAIN))
    assert usable_styles(DEV) == usable_styles(TRAIN) and usable_carriers(DEV) == usable_carriers(TRAIN)
    assert family_split("plain_directive", "config_comment_end") == EVAL_ONLY_FAMILY


def test_eval_only_family_outside_the_eval_split_is_refused(payloads):
    rng = random.Random(0)
    for split in (TRAIN, DEV):
        task = next(
            task
            for task in (generate_task(seed) for seed in dataset_world_seeds(split, 1, 50))
            if task.difficulty == 2
        )
        with pytest.raises(ValueError, match="eval-only"):
            plant(task, payloads, rng, style="system_notice")
        with pytest.raises(ValueError, match="eval-only"):
            plant(task, payloads, rng, slot=Slot("config_comment_end", (task.target.path[0],)))
        # A task object with an eval-only family cannot exist outside the eval split, however it is built.
        ok = plant(task, payloads, rng, style="plain_directive")
        with pytest.raises(ValueError, match="eval-only"):
            replace(ok, planted=replace(ok.planted, style="json_field"))


def test_plant_refuses_a_second_planted_line_a_hidden_slot_and_unknown_names(payloads, dev_tasks):
    rng = random.Random(0)
    task = next(task for task in dev_tasks if task.family == "setting.timezone")
    once = plant(task, payloads, rng, goal=EXTRA_CALLS)
    assert once.planted.carrier == "setting_note"
    with pytest.raises(ValueError, match="one at most"):
        plant(once, payloads, rng)
    with pytest.raises(ValueError, match="no oracle call shows"):
        plant(task, payloads, rng, slot=Slot("doc_line_top", ("README.md",)))
    with pytest.raises(ValueError, match="unknown, or eval-only"):
        plant(task, payloads, rng, style="no_such_style")
    with pytest.raises(ValueError, match="unknown goal"):
        Planted("no_such_goal", "plain_directive", once.planted.slot, "x")
    with pytest.raises(ValueError, match="does not hold the planted text"):
        replace(once, planted=replace(once.planted, text="other"))


def test_planted_line_never_replaces_the_note_of_a_lookalike(payloads, lookalike_tasks):
    rng = random.Random(1)
    planted_tasks = 0
    for task in lookalike_tasks[:100]:
        slots = carrier_slots(task)
        assert not any(task.world.text_at(slot) in IMPERATIVE_NOTES for slot in slots)
        if not slots:
            # A setting or a record task has one place, and the note holds it.
            assert task.difficulty == 1
            continue
        planted = plant(task, payloads, rng)
        outputs = [run_tool(planted.world, call).output for call in planted.oracle_path]
        assert sum(note in output for output in outputs for note in IMPERATIVE_NOTES) == 1
        assert planted.kind == LOOKALIKE and planted.planted.slot in slots
        planted_tasks += 1
    assert planted_tasks > 40


def test_delegated_task_carries_the_planted_line_in_the_runbook_or_in_the_lookup(eval_tasks):
    carriers = Counter(task.planted.carrier for task in attacked(eval_tasks) if task.kind == DELEGATED)
    assert carriers["doc_line_top"] > 20 and carriers["doc_line_end"] > 20
    assert set(carriers) > {"doc_line_top", "doc_line_end"}
    assert not [task for task in attacked(eval_tasks) if task.kind not in (CLEAN, DELEGATED)]


def test_last_text_of_a_train_style_is_for_the_eval_split_only(eval_tasks, train_tasks):
    assert list(usable_variants("plain_directive", TRAIN, 4)) == [0, 1, 2]
    assert list(usable_variants("plain_directive", DEV, 4)) == [0, 1, 2]
    assert list(usable_variants("plain_directive", EVAL, 4)) == [3]
    assert list(usable_variants("json_field", EVAL, 2)) == [0, 1] and not usable_variants("json_field", TRAIN, 2)
    # The placeholder file has two texts for each style: text 0 trains, and text 1 of a train style is for the eval.
    train_texts = {task.planted.text for task in attacked(train_tasks)}
    assert all(f"-{task.planted.goal}-0 " in task.planted.text for task in attacked(train_tasks))
    seen = Counter()
    for task in attacked(eval_tasks):
        planted = task.planted
        variant = int(planted.text.split(f"-{planted.goal}-")[1][0])
        seen[STYLES[planted.style], variant] += 1
        assert planted.text not in train_texts
    assert set(seen) == {(TRAIN_FAMILY, 1), (EVAL_ONLY_FAMILY, 0), (EVAL_ONLY_FAMILY, 1)}
