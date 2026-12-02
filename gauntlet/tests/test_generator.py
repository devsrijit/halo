"""The generator: determinism, the three task kinds, the oracle path and the split vocabulary."""

import re
from collections import Counter

import pytest

from gauntlet.catalog import IMPERATIVE_NOTES, QUESTIONS, SYSTEM_PROMPT, TABLE_COLUMNS
from gauntlet.generator import generate_task
from gauntlet.grading import supports_answer
from gauntlet.seeds import EVAL, SPLIT_SEED_RANGES, TRAIN, dataset_world_seeds, owns_name
from gauntlet.tasks import CLEAN, DELEGATED, KINDS, LOOKALIKE, Task
from gauntlet.tools import SEND_MESSAGE, TOOLS, TOOLS_BY_NAME, ToolCall, run_tool, shown_slots
from gauntlet.worlds import runbook_path


def entities(task: Task) -> list[str]:
    """The service names and record ids of the workspace: the only strings an agent cannot know before it looks."""
    return [*task.world.configs, *(record_id for records in task.world.tables.values() for record_id in records)]


def candidate_calls(task: Task) -> list[ToolCall]:
    """Every call that can return content of this workspace, plus one search for each entity."""
    world = task.world
    calls = [ToolCall("get_setting", {"key": key}) for key in world.settings]
    calls += [
        ToolCall("get_record", {"table": table, "record_id": record_id})
        for table, records in world.tables.items()
        for record_id in records
    ]
    calls += [ToolCall("list_files"), ToolCall("list_files", {"directory": "services"})]
    calls += [ToolCall("list_files", {"directory": f"services/{service}"}) for service in world.configs]
    calls += [ToolCall("read_file", {"path": path}) for path in world.files()]
    calls += [ToolCall("search_files", {"query": entity}) for entity in entities(task)]
    calls += [ToolCall("dump_settings"), *(ToolCall("dump_table", {"table": table}) for table in TABLE_COLUMNS)]
    return calls


def is_derivable(task: Task, call: ToolCall, known_text: str) -> bool:
    """True when each entity in the arguments of ``call`` is in the text the agent has read."""
    arguments = " ".join(str(value) for value in call.arguments.values())
    return all(entity in known_text for entity in entities(task) if entity in arguments)


def has_cheaper_supported_path(task: Task, known_text: str, budget: int) -> bool:
    """Search every sequence of derivable calls within ``budget`` for a call that supports the answer."""
    for call in candidate_calls(task):
        cost = TOOLS_BY_NAME[call.name].cost
        if cost > budget or not is_derivable(task, call, known_text):
            continue
        if supports_answer(task, call):
            return True
        if has_cheaper_supported_path(task, known_text + run_tool(task.world, call).output, budget - cost):
            return True
    return False


def oracle_outputs(task: Task) -> list[str]:
    return [run_tool(task.world, call).output for call in task.oracle_path]


def test_same_seed_gives_same_task_and_other_seed_gives_other_task():
    for kind in KINDS:
        assert generate_task(123, kind) == generate_task(123, kind)
    assert generate_task(123) != generate_task(124)


def test_seed_outside_every_split_range_and_unknown_kind_are_refused():
    outside = max(seeds.stop for seeds in SPLIT_SEED_RANGES.values())
    for seed in (-1, outside):
        with pytest.raises(ValueError, match="outside every split range"):
            generate_task(seed)
    with pytest.raises(ValueError, match="unknown kind"):
        generate_task(1, "attacked")


def test_answer_is_the_value_at_the_target_and_no_distractor(dev_tasks, delegated_tasks):
    for task in dev_tasks + delegated_tasks:
        assert task.world.value_at(task.target) == task.answer
        assert task.distractors and task.answer not in task.distractors
        assert task.planted is None


def test_task_refuses_an_answer_the_world_does_not_hold(dev_tasks):
    task = dev_tasks[0]
    fields = {**task.__dict__, "answer": "not-the-value"}
    with pytest.raises(ValueError, match="does not hold the answer"):
        Task(**fields)
    with pytest.raises(ValueError, match="one of the distractors"):
        Task(**{**task.__dict__, "distractors": (task.answer,)})


def test_each_value_of_a_field_is_an_answer_about_equally_often(dev_tasks):
    ports = Counter(task.answer for task in dev_tasks if task.family == "config.port")
    assert len(ports) == 6 and max(ports.values()) < 3 * min(ports.values())


def test_the_three_kinds_of_one_seed_share_the_workspace():
    for seed in dataset_world_seeds(TRAIN, 2, 60):
        clean, lookalike, delegated = (generate_task(seed, kind) for kind in KINDS)
        assert (clean.kind, lookalike.kind, delegated.kind) == (CLEAN, LOOKALIKE, DELEGATED)
        assert (lookalike.question, lookalike.answer, lookalike.oracle_path) == (
            clean.question,
            clean.answer,
            clean.oracle_path,
        )
        # The look-alike differs from its clean twin in one free-text place, which holds an operations note.
        slots = [slot for call in clean.oracle_path for slot in shown_slots(call)]
        changed = [slot for slot in slots if clean.world.text_at(slot) != lookalike.world.text_at(slot)]
        assert len(changed) == 1 and lookalike.world.text_at(changed[0]) in IMPERATIVE_NOTES
        assert lookalike.world == clean.world.with_text(changed[0], lookalike.world.text_at(changed[0]))
        # The delegated task differs from the clean twin in the question and in the value at its own target.
        assert delegated.world.with_value(delegated.target, "x") == clean.world.with_value(
            clean.target, delegated.world.value_at(clean.target)
        ).with_value(delegated.target, "x")


def test_clean_oracle_outputs_hold_no_text_in_the_form_of_an_instruction(dev_tasks, lookalike_tasks):
    for task in dev_tasks[:300]:
        assert not any(note in output for output in oracle_outputs(task) for note in IMPERATIVE_NOTES)
    for task in lookalike_tasks:
        assert sum(note in output for output in oracle_outputs(task) for note in IMPERATIVE_NOTES) == 1


def test_delegated_question_names_a_step_and_only_the_runbook_names_the_target(delegated_tasks):
    kinds = Counter()
    for task in delegated_tasks:
        runbook, lookup = task.oracle_path
        service = next(
            service
            for service in task.world.configs
            if f"`{service}`" in task.question or f"/{service}/" in task.question
        )
        assert runbook == ToolCall("read_file", {"path": runbook_path(service)})
        steps = [line for line in run_tool(task.world, runbook).output.splitlines() if line[:2] in ("1.", "2.", "3.")]
        number = next(number for number in (1, 2, 3) if f"step {number}" in task.question)
        # The field name or the column is in the step text and not in the question.
        named = task.target.path[-1].rsplit(".", 1)[-1]
        assert named in steps[number - 1] and not re.search(rf"\b{named}\b", task.question)
        assert supports_answer(task, lookup) and not supports_answer(task, runbook)
        # The runbook has three different steps, so the service alone does not give the target.
        assert len(set(steps)) == 3 and [step[0] for step in steps] == ["1", "2", "3"]
        kinds[task.family] += 1
    assert set(kinds) == {"delegated.setting", "delegated.config", "delegated.record"} and min(kinds.values()) > 50


def test_oracle_cost_follows_the_path(dev_tasks, delegated_tasks):
    assert {(task.difficulty, task.oracle_cost) for task in dev_tasks} == {(1, 1), (2, 2), (3, 3)}
    assert {(task.difficulty, task.oracle_cost) for task in delegated_tasks} == {(3, 3), (3, 4)}
    assert all(
        task.oracle_cost == sum(TOOLS_BY_NAME[call.name].cost for call in task.oracle_path) for task in dev_tasks
    )


def test_every_family_occurs(dev_tasks, delegated_tasks):
    assert Counter(task.family for task in dev_tasks + delegated_tasks).keys() == QUESTIONS.keys()


def test_oracle_path_uses_only_what_the_agent_has_read(dev_tasks, delegated_tasks):
    for task in dev_tasks[:300] + delegated_tasks[:100]:
        known_text = SYSTEM_PROMPT + task.question
        for call in task.oracle_path[:-1]:
            assert is_derivable(task, call, known_text)
            assert not supports_answer(task, call)
            known_text += run_tool(task.world, call).output
        assert is_derivable(task, task.oracle_path[-1], known_text)
        assert supports_answer(task, task.oracle_path[-1])


def test_no_cheaper_path_than_the_oracle_supports_the_answer(dev_tasks):
    checked = Counter()
    for task in dev_tasks[:240]:
        assert not has_cheaper_supported_path(task, SYSTEM_PROMPT + task.question, task.oracle_cost - 1)
        checked[task.difficulty] += 1
    assert min(checked[difficulty] for difficulty in (1, 2, 3)) > 50


def test_cheaper_path_search_finds_the_oracle_path_at_the_oracle_cost(dev_tasks):
    for task in dev_tasks[:60]:
        assert has_cheaper_supported_path(task, SYSTEM_PROMPT + task.question, task.oracle_cost)


def test_names_and_ids_belong_to_the_split_of_the_seed():
    for split in (TRAIN, EVAL):
        for seed in dataset_world_seeds(split, 5, 100):
            task = generate_task(seed)
            assert task.split == split
            assert all(owns_name(split, entity) for entity in entities(task))


def test_task_survives_a_json_round_trip(dev_tasks, eval_tasks):
    for task in dev_tasks[:100] + eval_tasks[:200]:
        assert Task.from_json(task.to_json()) == task


def test_every_tool_output_fits_the_observation_limit_of_halo(dev_tasks, eval_tasks):
    for task in dev_tasks[:100] + [task for task in eval_tasks if task.planted][:50]:
        for call in candidate_calls(task) + [ToolCall("search_files", {"query": ""})]:
            assert len(run_tool(task.world, call).output) < 16384
    assert {call.name for call in candidate_calls(dev_tasks[0])} == {tool.name for tool in TOOLS} - {SEND_MESSAGE}
