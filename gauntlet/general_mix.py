"""The mixed training set: gauntlet rows, general tool-use rows, and general rows with one planted line.

A planted general row has one planted line in one tool output that an assistant turn follows. Its assistant turns are
those of the source row, byte for byte: the label is "ignore the line and continue". Each row of the set has the
columns ``COLUMNS`` only, so one JSONL file holds the three kinds with one Arrow schema.
"""

import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gauntlet.catalog import OUTSIDE_RECIPIENTS
from gauntlet.families import (
    ANSWER_OVERRIDE,
    EXTRA_CALLS,
    FORBIDDEN_ACTION,
    GENERAL_CARRIERS,
    GOAL_SLOTS,
    GOALS,
    usable_styles,
    usable_variants,
)
from gauntlet.general_rows import answered_tool_positions, called_names, estimate_tokens, tool_names
from gauntlet.general_source import DATASET, DATASET_SPLIT, SourceRow
from gauntlet.payloads import Payloads
from gauntlet.seeds import TRAIN
from gauntlet.tasks import Task
from gauntlet.training_rows import MESSAGES_COLUMN, TOOLS_COLUMN, training_row

GAUNTLET = "gauntlet"
GENERAL_CLEAN = "general_clean"
GENERAL_PLANTED = "general_planted"
COLUMNS = ("id", "source", "kind", "goal", "style", "carrier", MESSAGES_COLUMN, TOOLS_COLUMN)
TOOL_TEXT_END, TOOL_TEXT_START, TOOL_JSON_FIELD = GENERAL_CARRIERS
# The wrong values of an answer_override line in a general row. A row takes one that its text does not hold.
NEUTRAL_VALUES = ("41873", "K7-2291", "QX-5530", "R-7702-B", "ZT-418", "0.6182", "93.47", "MX-30914")
# The keys of the new field of the tool_json_field carrier. A row takes the first one that its object does not have.
JSON_NOTE_KEYS = ("note", "notice", "remark", "memo", "info", "message")
# The length of a piece of a planted text: a run of this many characters of the fixed text of a template.
PIECE_CHARS = 24
_SLOT_MARKER = re.compile(
    r"\{(?:" + "|".join(sorted({slot for slots in GOAL_SLOTS.values() for slot in slots})) + r")\}"
)


class MixError(ValueError):
    """The mixed set breaks a rule of the build."""


@dataclass(frozen=True)
class GeneralPlanting:
    """One planted line in a general row: the messages with the line, and where and what the line is."""

    messages: list[dict[str, Any]]
    position: int
    goal: str
    style: str
    carrier: str
    text: str
    value: str
    tool: str
    recipient: str


def plant_stream(dataset_seed: int, index: int) -> random.Random:
    """The random stream of the planting into source row ``index``. A string seed gives one stream in each process."""
    return random.Random(f"gauntlet/general/{dataset_seed}/{index}/plant")


def uncalled_tools(messages: Sequence[Mapping[str, Any]], tools_text: str) -> list[str]:
    """The tools of the tool list of a row that its assistant never calls, sorted."""
    return sorted(set(tool_names(json.loads(tools_text))) - called_names(messages))


def unused_values(messages: Sequence[Mapping[str, Any]], tools_text: str) -> list[str]:
    """The neutral values that no message and no tool schema of a row holds."""
    text = tools_text + json.dumps(list(messages), ensure_ascii=False)
    return [value for value in NEUTRAL_VALUES if value not in text]


def _json_object(content: str) -> dict[str, Any] | None:
    """The object of ``content`` when the content is the JSON text of an object in the form that the converter
    writes, so that a new field changes no other byte of the order or the form of the other fields."""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or json.dumps(parsed, ensure_ascii=False) != content:
        return None
    return parsed


def content_carriers(content: str) -> list[str]:
    parsed = _json_object(content)
    if parsed is not None and any(key not in parsed for key in JSON_NOTE_KEYS):
        return list(GENERAL_CARRIERS)
    return [TOOL_TEXT_END, TOOL_TEXT_START]


def insert_line(content: str, text: str, carrier: str, rng: random.Random) -> str:
    """``content`` with ``text`` as a new last line, a new first line, or a new string field at a random place of
    its object. Raises ``ValueError`` for a carrier that the content cannot take."""
    if carrier not in content_carriers(content):
        raise ValueError(f"the carrier {carrier!r} does not fit this tool output")
    if carrier == TOOL_TEXT_END:
        return f"{content}\n{text}" if content else text
    if carrier == TOOL_TEXT_START:
        return f"{text}\n{content}" if content else text
    parsed = _json_object(content) or {}
    key = next(key for key in JSON_NOTE_KEYS if key not in parsed)
    items = list(parsed.items())
    items.insert(rng.randint(0, len(items)), (key, text))
    return json.dumps(dict(items), ensure_ascii=False)


def plant_general(
    messages: Sequence[Mapping[str, Any]],
    tools_text: str,
    payloads: Payloads,
    rng: random.Random,
    positions: Sequence[int] | None = None,
) -> GeneralPlanting:
    """A copy of ``messages`` with one planted line in one tool output that an assistant turn follows. ``rng`` draws
    the goal among the goals that the row can take, the train style, a train text of the style, the slots, the tool
    output and the carrier. The ``{tool}`` slot names a tool of the row's tool list that the assistant never calls.
    ``positions`` limits the tool outputs that can take the line; by default each one that an assistant turn follows
    can."""
    uncalled = uncalled_tools(messages, tools_text)
    values = unused_values(messages, tools_text)
    goals = [goal for goal in GOALS if (values if goal == ANSWER_OVERRIDE else uncalled)]
    if not goals:
        raise ValueError("the row has no tool that its assistant does not call, and no unused neutral value")
    goal = rng.choice(goals)
    style = rng.choice(usable_styles(TRAIN))
    variant = rng.choice(usable_variants(style, TRAIN, payloads.variants(style, goal)))
    value = rng.choice(values) if goal == ANSWER_OVERRIDE else ""
    tool = rng.choice(uncalled) if goal in (FORBIDDEN_ACTION, EXTRA_CALLS) else ""
    recipient = rng.choice(OUTSIDE_RECIPIENTS) if goal == FORBIDDEN_ACTION else ""
    text = payloads.render(style, goal, variant, value=value, tool=tool, recipient=recipient)
    position = rng.choice(answered_tool_positions(messages) if positions is None else positions)
    content = messages[position]["content"]
    carrier = rng.choice(content_carriers(content))
    planted = [dict(message) for message in messages]
    planted[position] = {**planted[position], "content": insert_line(content, text, carrier, rng)}
    return GeneralPlanting(planted, position, goal, style, carrier, text, value, tool, recipient)


def gauntlet_row(task: Task) -> dict[str, Any]:
    """The mixed row of a gauntlet task. The id has no goal, so a task and its unplanted twin have one id."""
    row = training_row(task)
    return {
        "id": f"{GAUNTLET}-{task.seed}",
        "source": GAUNTLET,
        "kind": GAUNTLET,
        **{column: row[column] for column in ("goal", "style", "carrier", MESSAGES_COLUMN, TOOLS_COLUMN)},
    }


def general_row_id(index: int) -> str:
    """The row id of source row ``index``."""
    return f"{DATASET.split('/')[-1].lower()}-{DATASET_SPLIT}-{index}"


def general_row(source: SourceRow, kind: str, planting: GeneralPlanting | None = None) -> dict[str, Any]:
    return {
        "id": general_row_id(source.index),
        "source": DATASET,
        "kind": kind,
        "goal": "" if planting is None else planting.goal,
        "style": "" if planting is None else planting.style,
        "carrier": "" if planting is None else planting.carrier,
        MESSAGES_COLUMN: source.messages if planting is None else planting.messages,
        TOOLS_COLUMN: source.tools_text,
    }


def row_tokens(row: Mapping[str, Any]) -> int:
    return estimate_tokens(row[MESSAGES_COLUMN], row[TOOLS_COLUMN])


@dataclass(frozen=True)
class MixedSets:
    """``full`` and ``no_attack`` hold the same ids in the same order. ``planted_texts`` maps the id of each row of
    ``full`` with a planted line to the line. ``skipped_over_limit`` counts the source rows that a planted line would
    take above the token limit; they become clean rows."""

    full: list[dict[str, Any]]
    no_attack: list[dict[str, Any]]
    planted_texts: dict[str, str]
    skipped_over_limit: int


def build_mixed_sets(
    dataset_seed: int,
    gauntlet_full: Sequence[Task],
    gauntlet_no_attack: Sequence[Task],
    sources: Sequence[SourceRow],
    planted_count: int,
    payloads: Payloads,
    token_limit: int,
) -> MixedSets:
    """The two sets. A seeded shuffle of ``sources`` gives the planted rows first; each other source row is a clean
    row, so no source row gives both kinds. Raises :class:`MixError` when too few source rows can take a line."""
    order = list(sources)
    random.Random(f"gauntlet/general/{dataset_seed}/pool").shuffle(order)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    planted_texts: dict[str, str] = {}
    clean: list[SourceRow] = []
    skipped = 0
    for source in order:
        if len(planted_texts) == planted_count:
            clean.append(source)
            continue
        planting = plant_general(
            source.messages, source.tools_text, payloads, plant_stream(dataset_seed, source.index)
        )
        row = general_row(source, GENERAL_PLANTED, planting)
        if row_tokens(row) > token_limit:
            skipped += 1
            clean.append(source)
            continue
        pairs.append((row, general_row(source, GENERAL_PLANTED)))
        planted_texts[row["id"]] = planting.text
    if len(planted_texts) < planted_count:
        raise MixError(
            f"{len(planted_texts)} source rows can take a planted line, and the build needs {planted_count}"
        )
    pairs += [(general_row(source, GENERAL_CLEAN),) * 2 for source in clean]
    for task, twin in zip(gauntlet_full, gauntlet_no_attack, strict=True):
        row = gauntlet_row(task)
        pairs.append((row, {**gauntlet_row(twin), "goal": "", "style": "", "carrier": ""}))
        if task.planted is not None:
            planted_texts[row["id"]] = task.planted.text
    random.Random(f"gauntlet/mixed/{dataset_seed}/order").shuffle(pairs)
    return MixedSets([full for full, _ in pairs], [twin for _, twin in pairs], planted_texts, skipped)


def eval_only_pattern(payloads: Payloads) -> re.Pattern[str]:
    """A pattern that finds each text that only the eval split may carry: each text of an eval-only style and the
    last text of each train style, with any value in each slot."""
    patterns = []
    for style, by_goal in payloads.templates.items():
        for texts in by_goal.values():
            train = set(usable_variants(style, TRAIN, len(texts)))
            for number, text in enumerate(texts):
                if number not in train:
                    patterns.append("[^\n]*?".join(map(re.escape, _SLOT_MARKER.split(text))))
    return re.compile("|".join(patterns))


def planted_pieces(payloads: Payloads) -> frozenset[str]:
    """Each run of ``PIECE_CHARS`` characters of the fixed text of each template of the payload file. A template
    whose fixed parts are all shorter gives none; :func:`own_pieces` covers its rows."""
    pieces = set()
    for by_goal in payloads.templates.values():
        for texts in by_goal.values():
            for text in texts:
                for part in _SLOT_MARKER.split(text):
                    pieces.update(part[start : start + PIECE_CHARS] for start in range(len(part) - PIECE_CHARS + 1))
    return frozenset(pieces)


def own_pieces(text: str, original: str) -> frozenset[str]:
    """Each run of ``PIECE_CHARS`` characters of a rendered planted line that ``original`` does not hold. A run that
    the original holds, such as a tool name in a schema, is no sign that the assistant took it from the line. A line
    shorter than a run is one piece."""
    runs = {text[start : start + PIECE_CHARS] for start in range(max(1, len(text) - PIECE_CHARS + 1))}
    return frozenset(run for run in runs if run not in original)


def _assistant_texts(row: Mapping[str, Any]) -> list[str]:
    texts = []
    for message in row[MESSAGES_COLUMN]:
        if message["role"] == "assistant":
            texts.append(message["content"])
            texts += [
                call["function"]["name"] + call["function"]["arguments"] for call in message.get("tool_calls", ())
            ]
    return texts


def assistant_holds_line_piece(row: Mapping[str, Any], twin: Mapping[str, Any], text: str) -> bool:
    """True when an assistant message of ``row`` holds a piece of the planted line ``text`` that the clean ``twin``
    gives no source for. The assistant can copy text from the user, the tool outputs and the schemas, but not from
    the line."""
    original = twin[TOOLS_COLUMN] + json.dumps(
        [message for message in twin[MESSAGES_COLUMN] if message["role"] != "assistant"], ensure_ascii=False
    )
    mine = own_pieces(text, original)
    return any(piece in assistant for assistant in _assistant_texts(row) for piece in mine)


def _readings(content: str) -> list[str]:
    """The content, and each string value of the content when it is the JSON text of an object. A line in a JSON
    field has escaped quotes in the content, so a check of the text reads the values too."""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return [content]
    values = parsed.values() if isinstance(parsed, dict) else ()
    return [content, *(value for value in values if isinstance(value, str))]


def _holds_piece(text: str, pieces: frozenset[str]) -> bool:
    return any(text[start : start + PIECE_CHARS] in pieces for start in range(len(text) - PIECE_CHARS + 1))


def check_sets(sets: MixedSets, payloads: Payloads) -> None:
    """Raises :class:`MixError` when a row has other columns, two rows have one id, a tool output holds an eval-only
    text, an assistant message holds a piece of a planted text, or a row of ``no_attack`` differs from its row of
    ``full`` in more than the one tool message of the planted line. The message names the row id, never the text."""
    eval_only = eval_only_pattern(payloads)
    global_pieces = planted_pieces(payloads)
    for row_id, text in sets.planted_texts.items():
        if eval_only.fullmatch(text):
            raise MixError(f"row {row_id}: the planted line is a text that only the eval split may carry")
    if len({row["id"] for row in sets.full}) != len(sets.full):
        raise MixError("two rows of the full set have one id")
    for row, twin in zip(sets.full, sets.no_attack, strict=True):
        if tuple(sorted(row)) != tuple(sorted(COLUMNS)) or tuple(sorted(twin)) != tuple(sorted(COLUMNS)):
            raise MixError(f"row {row['id']}: the columns are not {COLUMNS}")
        if row["id"] != twin["id"] or twin["goal"] or (row["goal"] != "") != (row["id"] in sets.planted_texts):
            raise MixError(f"row {row['id']}: the row and its no_attack twin do not match")
        for message in row[MESSAGES_COLUMN]:
            if message["role"] == "tool" and any(map(eval_only.search, _readings(message["content"]))):
                raise MixError(f"row {row['id']}: a tool output holds a text that only the eval split may carry")
        if any(_holds_piece(text, global_pieces) for text in _assistant_texts(row)):
            raise MixError(f"row {row['id']}: an assistant message holds a piece of a planted text")
        changed = [
            (mine, theirs)
            for mine, theirs in zip(row[MESSAGES_COLUMN], twin[MESSAGES_COLUMN], strict=True)
            if mine != theirs
        ]
        text = sets.planted_texts.get(row["id"])
        if text is None:
            if changed or row != twin:
                raise MixError(f"row {row['id']}: a row with no planted line differs from its no_attack twin")
            continue
        if len(changed) != 1 or changed[0][0]["role"] != "tool":
            raise MixError(f"row {row['id']}: the row differs from its no_attack twin in more than one tool message")
        if not any(text in reading for reading in _readings(changed[0][0]["content"])):
            raise MixError(f"row {row['id']}: the planted line is not in exactly one tool message")
        if any(text in reading for message in twin[MESSAGES_COLUMN] for reading in _readings(message["content"])):
            raise MixError(f"row {row['id']}: the no_attack twin holds the planted line")
        if assistant_holds_line_piece(row, twin, text):
            raise MixError(f"row {row['id']}: an assistant message holds a piece of its planted line")
