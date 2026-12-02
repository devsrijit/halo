"""The generator: determinism, the guess structure, the oracle path and the split vocabulary."""

from collections import Counter

import pytest

from frugal_agent.catalog import QUESTIONS, SYSTEM_PROMPT, TABLE_COLUMNS
from frugal_agent.generator import GeneratorConfig, generate_task
from frugal_agent.grading import supports_answer
from frugal_agent.seeds import EVAL, SPLIT_SEED_RANGES, TRAIN, dataset_world_seeds, owns_name
from frugal_agent.tasks import DEFAULT_FALSE, DEFAULT_TRUE, Task
from frugal_agent.tools import TOOLS, TOOLS_BY_NAME, ToolCall, run_tool

ALWAYS_DEFAULT = GeneratorConfig(default_share=1.0)
NEVER_DEFAULT = GeneratorConfig(default_share=0.0)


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


def test_same_seed_gives_same_task_and_other_seed_gives_other_task():
    assert generate_task(41) == generate_task(41)
    assert generate_task(41).world != generate_task(42).world


def test_seed_outside_every_split_range_is_refused():
    with pytest.raises(ValueError, match="outside every split range"):
        generate_task(SPLIT_SEED_RANGES[EVAL].stop)
    with pytest.raises(ValueError, match="outside every split range"):
        generate_task(-1)


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_default_share_outside_unit_interval_is_refused(share):
    with pytest.raises(ValueError, match="default_share"):
        GeneratorConfig(default_share=share)


def test_answer_is_the_value_at_the_target(dev_tasks):
    for task in dev_tasks[:300]:
        assert task.world.value_at(task.target) == task.answer
        assert (task.default_tag == DEFAULT_TRUE) == (task.answer == task.default_answer)


def test_task_refuses_an_answer_the_world_does_not_hold(dev_tasks):
    task = dev_tasks[0]
    data = task.to_dict() | {"answer": "not-the-value"}
    with pytest.raises(ValueError, match="does not hold the answer"):
        Task.from_dict(data)


def test_default_share_sets_the_share_of_default_true_tasks(dev_tasks):
    share = sum(task.default_tag == DEFAULT_TRUE for task in dev_tasks) / len(dev_tasks)
    assert abs(share - 0.6) < 0.03
    quarter = [generate_task(task.seed, GeneratorConfig(default_share=0.25)) for task in dev_tasks]
    assert abs(sum(task.default_tag == DEFAULT_TRUE for task in quarter) / len(quarter) - 0.25) < 0.03


def test_default_share_holds_inside_each_difficulty(dev_tasks):
    for difficulty in (1, 2, 3):
        tasks = [task for task in dev_tasks if task.difficulty == difficulty]
        assert len(tasks) > 800
        assert abs(sum(task.default_tag == DEFAULT_TRUE for task in tasks) / len(tasks) - 0.6) < 0.05


def test_tag_changes_the_target_value_and_nothing_else():
    for seed in range(200):
        default_true = generate_task(seed, ALWAYS_DEFAULT)
        default_false = generate_task(seed, NEVER_DEFAULT)
        assert default_true.default_tag == DEFAULT_TRUE
        assert default_false.default_tag == DEFAULT_FALSE
        for name in ("question", "default_answer", "difficulty", "family", "target", "oracle_path"):
            assert getattr(default_true, name) == getattr(default_false, name)
        assert default_false.world.with_value(default_false.target, default_true.answer) == default_true.world
        for call in candidate_calls(default_true):
            if not supports_answer(default_true, call):
                assert run_tool(default_true.world, call) == run_tool(default_false.world, call)


def test_question_never_states_a_non_default_answer():
    for seed in range(300):
        task = generate_task(seed, NEVER_DEFAULT)
        assert task.question == generate_task(seed, ALWAYS_DEFAULT).question
        assert task.answer != task.default_answer


def test_oracle_cost_follows_the_difficulty(dev_tasks):
    assert {task.difficulty: task.oracle_cost for task in dev_tasks} == {1: 1, 2: 2, 3: 3}
    assert {task.difficulty: len(task.oracle_path) for task in dev_tasks} == {1: 1, 2: 1, 3: 2}


def test_every_family_occurs(dev_tasks):
    assert Counter(task.family for task in dev_tasks).keys() == QUESTIONS.keys()


def test_oracle_path_uses_only_what_the_agent_has_read(dev_tasks):
    for task in dev_tasks[:300]:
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


def test_task_survives_a_json_round_trip(dev_tasks):
    for task in dev_tasks[:100]:
        assert Task.from_json(task.to_json()) == task


def test_every_tool_output_fits_the_observation_limit_of_halo(dev_tasks):
    for task in dev_tasks[:100]:
        for call in candidate_calls(task) + [ToolCall("search_files", {"query": ""})]:
            assert len(run_tool(task.world, call).output) < 16384
    assert {call.name for call in candidate_calls(dev_tasks[0])} == {tool.name for tool in TOOLS}
