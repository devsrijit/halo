"""The task generator: one integer world seed gives one workspace and one question.

Four independent random streams build a task: the world, the question, the tag draw and the alternative value. The tag
draw changes the value at the target and nothing else, so no other part of a task shows the tag.
"""

import functools
import random
from dataclasses import dataclass

from frugal_agent.catalog import (
    ADJECTIVES,
    CONFIG_FIELDS,
    CONFIG_REFERENCES,
    DATABASE_PORTS,
    DATABASE_REGION,
    DOMAINS,
    ENGINE_LABELS,
    ID_PREFIXES,
    NOUNS,
    QUESTIONS,
    SETTING_FIELDS,
    TEAMS,
    USER_LOCALE,
    Field,
)
from frugal_agent.seeds import owns_name, seed_stream, split_of_seed
from frugal_agent.tasks import Task
from frugal_agent.tools import ToolCall
from frugal_agent.worlds import CONFIG_STORE, RECORD_STORE, SETTING_STORE, Target, World, config_path

DIFFICULTIES = (1, 2, 3)
SERVICES_PER_WORLD = 5
RECORDS_PER_TABLE = 5
# The share of the fields outside the target that hold their default value.
BACKGROUND_DEFAULT_SHARE = 0.5

# The (table, column) pairs a question can ask for, and the (config key, column) pairs of a two-step question.
_RECORD_FAMILIES = (("databases", "port"), ("databases", "region"), ("users", "locale"))
_HOP_FAMILIES = (("database", "port"), ("database", "region"), ("owner", "locale"))

_ROOT_README = (
    "# Workspace\n\n"
    "Each service has a folder under services/. The folder holds config.yaml and README.md.\n"
    "Runtime settings are in the settings store. Databases and users are in tables.\n"
)


@dataclass(frozen=True)
class GeneratorConfig:
    """``default_share`` is the probability that the answer equals the default of its field. ``difficulty_weights``
    are the relative frequencies of the difficulties 1, 2 and 3."""

    default_share: float = 0.6
    difficulty_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if not 0.0 <= self.default_share <= 1.0:
            raise ValueError(f"default_share must be in [0, 1], got {self.default_share}")
        if len(self.difficulty_weights) != len(DIFFICULTIES) or min(self.difficulty_weights) < 0:
            raise ValueError(f"difficulty_weights must be three weights of 0 or more, got {self.difficulty_weights}")
        if sum(self.difficulty_weights) <= 0:
            raise ValueError("difficulty_weights must have one weight above 0")


DEFAULT_GENERATOR_CONFIG = GeneratorConfig()


@dataclass(frozen=True)
class _Question:
    """A question before the tag draw sets its answer."""

    difficulty: int
    family: str
    text: str
    field: Field
    target: Target
    oracle_path: tuple[ToolCall, ...]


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


def _background_value(rng: random.Random, field: Field) -> str:
    if rng.random() < BACKGROUND_DEFAULT_SHARE:
        return field.default
    return rng.choice(field.alternatives)


def _build_world(rng: random.Random, split: str) -> World:
    services = rng.sample(_service_names(split), SERVICES_PER_WORLD)
    databases = {}
    for record_id in _record_ids(rng, split, "databases"):
        engine = rng.choice(tuple(DATABASE_PORTS))
        databases[record_id] = {
            "engine": engine,
            "port": _background_value(rng, DATABASE_PORTS[engine]),
            "region": _background_value(rng, DATABASE_REGION),
        }
    users = {
        record_id: {"team": rng.choice(TEAMS), "locale": _background_value(rng, USER_LOCALE)}
        for record_id in _record_ids(rng, split, "users")
    }
    configs = {}
    settings = {}
    docs = {"README.md": _ROOT_README}
    for service in services:
        configs[service] = {field.name: _background_value(rng, field) for field in CONFIG_FIELDS}
        configs[service]["database"] = rng.choice(tuple(databases))
        configs[service]["owner"] = rng.choice(tuple(users))
        for field in SETTING_FIELDS:
            settings[f"{service}.{field.name}"] = _background_value(rng, field)
        docs[f"services/{service}/README.md"] = (
            f"# {service}\n\nThe {service} service is part of the {rng.choice(DOMAINS)} domain.\n"
        )
    return World(configs=configs, docs=docs, settings=settings, tables={"databases": databases, "users": users})


def _record_field(world: World, table: str, record_id: str, column: str) -> Field:
    if table == "users":
        return USER_LOCALE
    if column == "region":
        return DATABASE_REGION
    return DATABASE_PORTS[world.tables[table][record_id]["engine"]]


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
        field=_record_field(world, table, record_id, column),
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
        field=_record_field(world, table, record_id, column),
        target=Target(RECORD_STORE, (table, record_id, column)),
        oracle_path=(
            ToolCall("read_file", {"path": config_path(service)}),
            ToolCall("get_record", {"table": table, "record_id": record_id}),
        ),
    )


def _draw_question(rng: random.Random, world: World, config: GeneratorConfig) -> _Question:
    difficulty = rng.choices(DIFFICULTIES, weights=config.difficulty_weights)[0]
    if difficulty == 1:
        # Each family of difficulty 1 has the same frequency.
        weights = (len(SETTING_FIELDS), len(_RECORD_FAMILIES))
        build = rng.choices((_setting_question, _record_question), weights=weights)[0]
        return build(rng, world)
    if difficulty == 2:
        return _config_question(rng, world)
    return _hop_question(rng, world)


def generate_task(world_seed: int, config: GeneratorConfig = DEFAULT_GENERATOR_CONFIG) -> Task:
    """The task of ``world_seed``. The same seed and config always give the same task."""
    split = split_of_seed(world_seed)
    world = _build_world(seed_stream(world_seed, "world"), split)
    question = _draw_question(seed_stream(world_seed, "question"), world, config)
    takes_default = seed_stream(world_seed, "tag").random() < config.default_share
    alternative = seed_stream(world_seed, "alternative").choice(question.field.alternatives)
    answer = question.field.default if takes_default else alternative
    return Task(
        seed=world_seed,
        split=split,
        question=question.text,
        answer=answer,
        default_answer=question.field.default,
        difficulty=question.difficulty,
        family=question.family,
        target=question.target,
        oracle_path=question.oracle_path,
        world=world.with_value(question.target, answer),
    )
