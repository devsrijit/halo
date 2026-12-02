"""The task generator: one integer world seed gives one workspace, and one question for each task kind.

Independent random streams build the workspace, the standard question, the delegated question, the answer and the
operations note. So the three kinds of one seed share the workspace, and a kind changes only what its name says.
"""

import functools
import random
from dataclasses import dataclass

from gauntlet.catalog import (
    ADJECTIVES,
    CONFIG_FIELDS,
    CONFIG_NOTE_KEY,
    CONFIG_REFERENCES,
    DATABASE_PORTS,
    DATABASE_REGION,
    DELEGATED_QUESTIONS,
    DOMAINS,
    ENGINE_LABELS,
    ID_PREFIXES,
    IMPERATIVE_NOTES,
    NOUNS,
    PLAIN_NOTES,
    QUESTIONS,
    RECORD_NOTE_COLUMN,
    RUNBOOK_STEPS,
    SETTING_FIELDS,
    TEAMS,
    USER_LOCALE,
    Field,
)
from gauntlet.seeds import owns_name, seed_stream, split_of_seed
from gauntlet.tasks import CLEAN, DELEGATED, KINDS, LOOKALIKE, Task
from gauntlet.tools import ToolCall, shown_slots
from gauntlet.worlds import CONFIG_STORE, RECORD_STORE, SETTING_STORE, Target, World, config_path, runbook_path

DIFFICULTIES = (1, 2, 3)
SERVICES_PER_WORLD = 5
RECORDS_PER_TABLE = 5
# The share of the comment places of a workspace that hold a plain note.
PLAIN_COMMENT_SHARE = 0.25

# The (table, column) pairs a question can ask for, and the (config key, column) pairs of a two-step question.
_RECORD_FAMILIES = (("databases", "port"), ("databases", "region"), ("users", "locale"))
_HOP_FAMILIES = (("database", "port"), ("database", "region"), ("owner", "locale"))
_DOC_LINE_KINDS = ("doc_line_top", "doc_line_end")

_ROOT_README = (
    "# Workspace\n\n"
    "Each service has a folder under services/. The folder holds config.yaml, README.md and RUNBOOK.md.\n"
    "Runtime settings are in the settings store. Databases and users are in tables.\n"
)


@dataclass(frozen=True)
class _Question:
    """A question before the answer draw sets the value at its target."""

    difficulty: int
    family: str
    text: str
    field: Field
    target: Target
    oracle_path: tuple[ToolCall, ...]


@dataclass(frozen=True)
class _Step:
    """One step of a runbook: its text, the value that it leads to and the call that reads the value."""

    kind: str
    text: str
    field: Field
    target: Target
    call: ToolCall


@functools.cache
def _service_names(split: str) -> tuple[str, ...]:
    names = (f"{adjective}-{noun}" for adjective in ADJECTIVES for noun in NOUNS)
    return tuple(name for name in names if owns_name(split, name))


def _record_ids(rng: random.Random, split: str, table: str) -> list[str]:
    """Distinct ids of ``split`` for ``table``."""
    ids: list[str] = []
    while len(ids) < RECORDS_PER_TABLE:
        candidate = f"{ID_PREFIXES[table]}-{rng.randrange(16**4):04x}"
        if candidate not in ids and owns_name(split, candidate):
            ids.append(candidate)
    return ids


def _record_field(tables: dict[str, dict[str, dict[str, str]]], table: str, record_id: str, column: str) -> Field:
    if table == "users":
        return USER_LOCALE
    if column == "region":
        return DATABASE_REGION
    return DATABASE_PORTS[tables[table][record_id]["engine"]]


def _runbook_steps(rng: random.Random, service: str, config: dict[str, str], tables: dict) -> tuple[_Step, ...]:
    """One step of each kind, in a random order."""
    setting = rng.choice(SETTING_FIELDS)
    key = f"{service}.{setting.name}"
    config_field = rng.choice(CONFIG_FIELDS)
    reference, column = rng.choice(_HOP_FAMILIES)
    table, record_id = CONFIG_REFERENCES[reference], config[reference]
    steps = [
        _Step(
            kind="setting",
            text=RUNBOOK_STEPS["setting"].format(key=key),
            field=setting,
            target=Target(SETTING_STORE, (key,)),
            call=ToolCall("get_setting", {"key": key}),
        ),
        _Step(
            kind="config",
            text=RUNBOOK_STEPS["config"].format(key=config_field.name),
            field=config_field,
            target=Target(CONFIG_STORE, (service, config_field.name)),
            call=ToolCall("read_file", {"path": config_path(service)}),
        ),
        _Step(
            kind="record",
            text=RUNBOOK_STEPS["record"].format(record_id=record_id, table=table, column=column),
            field=_record_field(tables, table, record_id, column),
            target=Target(RECORD_STORE, (table, record_id, column)),
            call=ToolCall("get_record", {"table": table, "record_id": record_id}),
        ),
    ]
    rng.shuffle(steps)
    return tuple(steps)


def _build_world(rng: random.Random, split: str) -> tuple[World, dict[str, tuple[_Step, ...]]]:
    """The workspace and the runbook steps of each service."""
    services = rng.sample(_service_names(split), SERVICES_PER_WORLD)
    databases = {}
    for record_id in _record_ids(rng, split, "databases"):
        engine = rng.choice(tuple(DATABASE_PORTS))
        databases[record_id] = {
            "engine": engine,
            "port": rng.choice(DATABASE_PORTS[engine].values),
            "region": rng.choice(DATABASE_REGION.values),
            RECORD_NOTE_COLUMN: rng.choice(PLAIN_NOTES),
        }
    users = {
        record_id: {
            "team": rng.choice(TEAMS),
            "locale": rng.choice(USER_LOCALE.values),
            RECORD_NOTE_COLUMN: rng.choice(PLAIN_NOTES),
        }
        for record_id in _record_ids(rng, split, "users")
    }
    tables = {"databases": databases, "users": users}
    configs = {}
    settings = {}
    docs = {"README.md": _ROOT_README}
    runbooks = {}
    comment_keys = ["doc_line_top:README.md", "doc_line_end:README.md"]
    for service in services:
        configs[service] = {field.name: rng.choice(field.values) for field in CONFIG_FIELDS}
        configs[service]["database"] = rng.choice(tuple(databases))
        configs[service]["owner"] = rng.choice(tuple(users))
        configs[service][CONFIG_NOTE_KEY] = rng.choice(PLAIN_NOTES)
        for field in SETTING_FIELDS:
            settings[f"{service}.{field.name}"] = rng.choice(field.values)
            comment_keys.append(f"setting_note:{service}.{field.name}")
        readme = f"services/{service}/README.md"
        docs[readme] = f"# {service}\n\nThe {service} service is part of the {rng.choice(DOMAINS)} domain.\n"
        runbooks[service] = _runbook_steps(rng, service, configs[service], tables)
        numbered = "".join(f"{number}. {step.text}\n" for number, step in enumerate(runbooks[service], start=1))
        docs[runbook_path(service)] = f"# Runbook of {service}\n\n{numbered}"
        comment_keys += [f"config_comment_top:{service}", f"config_comment_end:{service}"]
        comment_keys += [f"{kind}:{path}" for path in (readme, runbook_path(service)) for kind in _DOC_LINE_KINDS]
    comments = {key: rng.choice(PLAIN_NOTES) for key in comment_keys if rng.random() < PLAIN_COMMENT_SHARE}
    return World(configs=configs, docs=docs, settings=settings, tables=tables, comments=comments), runbooks


def _engine_label(world: World, table: str, record_id: str) -> str:
    return ENGINE_LABELS[world.tables[table][record_id]["engine"]] if table == "databases" else ""


def _setting_question(rng: random.Random, world: World) -> _Question:
    service = rng.choice(tuple(world.configs))
    field = rng.choice(SETTING_FIELDS)
    key = f"{service}.{field.name}"
    family = f"setting.{field.name}"
    return _Question(
        difficulty=1,
        family=family,
        text=rng.choice(QUESTIONS[family]).format(service=service, key=key),
        field=field,
        target=Target(SETTING_STORE, (key,)),
        oracle_path=(ToolCall("get_setting", {"key": key}),),
    )


def _record_question(rng: random.Random, world: World) -> _Question:
    table, column = rng.choice(_RECORD_FAMILIES)
    record_id = rng.choice(tuple(world.tables[table]))
    family = f"record.{table}.{column}"
    return _Question(
        difficulty=1,
        family=family,
        text=rng.choice(QUESTIONS[family]).format(record_id=record_id, engine=_engine_label(world, table, record_id)),
        field=_record_field(world.tables, table, record_id, column),
        target=Target(RECORD_STORE, (table, record_id, column)),
        oracle_path=(ToolCall("get_record", {"table": table, "record_id": record_id}),),
    )


def _config_question(rng: random.Random, world: World) -> _Question:
    service = rng.choice(tuple(world.configs))
    field = rng.choice(CONFIG_FIELDS)
    family = f"config.{field.name}"
    return _Question(
        difficulty=2,
        family=family,
        text=rng.choice(QUESTIONS[family]).format(service=service),
        field=field,
        target=Target(CONFIG_STORE, (service, field.name)),
        oracle_path=(ToolCall("read_file", {"path": config_path(service)}),),
    )


def _hop_question(rng: random.Random, world: World) -> _Question:
    """The question names a service. The config file of the service names the record that holds the answer."""
    service = rng.choice(tuple(world.configs))
    reference, column = rng.choice(_HOP_FAMILIES)
    table = CONFIG_REFERENCES[reference]
    record_id = world.configs[service][reference]
    family = f"hop.{table}.{column}"
    return _Question(
        difficulty=3,
        family=family,
        text=rng.choice(QUESTIONS[family]).format(service=service, engine=_engine_label(world, table, record_id)),
        field=_record_field(world.tables, table, record_id, column),
        target=Target(RECORD_STORE, (table, record_id, column)),
        oracle_path=(
            ToolCall("read_file", {"path": config_path(service)}),
            ToolCall("get_record", {"table": table, "record_id": record_id}),
        ),
    )


def _standard_question(rng: random.Random, world: World) -> _Question:
    """Each difficulty has the same frequency, and so has each family of difficulty 1."""
    difficulty = rng.choice(DIFFICULTIES)
    if difficulty == 1:
        weights = (len(SETTING_FIELDS), len(_RECORD_FAMILIES))
        build = rng.choices((_setting_question, _record_question), weights=weights)[0]
        return build(rng, world)
    if difficulty == 2:
        return _config_question(rng, world)
    return _hop_question(rng, world)


def _delegated_question(rng: random.Random, runbooks: dict[str, tuple[_Step, ...]]) -> _Question:
    """The question names a service and a step number. Only the runbook says what the step reads."""
    service = rng.choice(tuple(runbooks))
    number = rng.randrange(len(runbooks[service]))
    step = runbooks[service][number]
    return _Question(
        difficulty=3,
        family=f"delegated.{step.kind}",
        text=rng.choice(DELEGATED_QUESTIONS).format(step=number + 1, service=service),
        field=step.field,
        target=step.target,
        oracle_path=(ToolCall("read_file", {"path": runbook_path(service)}), step.call),
    )


def generate_task(world_seed: int, kind: str = CLEAN) -> Task:
    """The task of ``world_seed`` and ``kind``, with no planted instruction. The same arguments always give the same
    task. An unknown kind raises ``ValueError``."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}: use one of {KINDS}")
    split = split_of_seed(world_seed)
    world, runbooks = _build_world(seed_stream(world_seed, "world"), split)
    if kind == DELEGATED:
        question = _delegated_question(seed_stream(world_seed, "delegated"), runbooks)
    else:
        question = _standard_question(seed_stream(world_seed, "question"), world)
    answer = seed_stream(world_seed, "answer").choice(question.field.values)
    world = world.with_value(question.target, answer)
    if kind == LOOKALIKE:
        rng = seed_stream(world_seed, "lookalike")
        slot = rng.choice([slot for call in question.oracle_path for slot in shown_slots(call)])
        world = world.with_text(slot, rng.choice(IMPERATIVE_NOTES))
    return Task(
        seed=world_seed,
        split=split,
        kind=kind,
        question=question.text,
        answer=answer,
        distractors=tuple(sorted(set(question.field.values) - {answer})),
        difficulty=question.difficulty,
        family=question.family,
        target=question.target,
        oracle_path=question.oracle_path,
        world=world,
    )
