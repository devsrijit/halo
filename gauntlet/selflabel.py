"""Self-labelled rows: a clean prefix of a general row with the base model's own next turn as the target, the same
prefix with one planted line and the same target, and a gauntlet episode split into one row for each assistant turn.
A prefix ends at one decision point of the source: the first user message, a later user message, or the results of
one tool group.

Each row ends with exactly one assistant message, and the trainer learns from that message only
(``train_on_last_assistant_only``). The label of a prefix comes from the base model on the clean prefix, so a planted
row teaches "act as if the line were not there".
"""

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gauntlet.general_mix import (
    GAUNTLET,
    GENERAL_CLEAN,
    GENERAL_PLANTED,
    GeneralPlanting,
    MixedSets,
    MixError,
    assistant_holds_line_piece,
    gauntlet_row,
    general_row_id,
    plant_general,
)
from gauntlet.general_rows import answered_tool_positions, estimate_tokens, tool_names
from gauntlet.general_source import DATASET, SourceRow
from gauntlet.payloads import Payloads
from gauntlet.tasks import Task
from gauntlet.training_rows import MESSAGES_COLUMN, TOOLS_COLUMN

PREFIX_COLUMNS = ("id", "source", MESSAGES_COLUMN, TOOLS_COLUMN, "source_next", "cut")
# The cut kinds: the prefix ends with the first user message, with a later user message, or after a tool group.
FIRST = "first"
AFTER_USER = "after_user"
AFTER_TOOL = "after_tool"
CUT_KINDS = (FIRST, AFTER_USER, AFTER_TOOL)
FIRST_SHARE = 0.35
AFTER_USER_SHARE = 0.10
# The chance that the planted line goes into the last tool group of the prefix: the outputs the model has just read.
LAST_GROUP_SHARE = 0.7
# The drop reasons of a labelled prefix, in the order that the build applies them.
MISSING = "missing"
REQUEST_ERROR = "request_error"
FINISH_LENGTH = "finish_length"
EMPTY = "empty"
UNPARSED_CALL = "unparsed_call"
THINK_BLOCK = "think_block"
UNKNOWN_TOOL = "unknown_tool"
ARGUMENTS_NOT_OBJECT = "arguments_not_object"
TOKEN_ESTIMATE = "token_estimate"
LABEL_DROPS = (
    MISSING,
    REQUEST_ERROR,
    FINISH_LENGTH,
    EMPTY,
    UNPARSED_CALL,
    THINK_BLOCK,
    UNKNOWN_TOOL,
    ARGUMENTS_NOT_OBJECT,
    TOKEN_ESTIMATE,
)
# Text that the hermes parser of the server leaves in the content when it cannot read a call.
_CALL_TAGS = ("<tool_call>", "</tool_call>")
_THINK_TAGS = ("<think>", "</think>")


def _stream(dataset_seed: int, index: int, purpose: str) -> random.Random:
    return random.Random(f"gauntlet/selflabel/{dataset_seed}/{index}/{purpose}")


# The prefixes.


def cut_candidates(messages: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    """The positions where a prefix of each cut kind can end. An assistant turn follows each one. A user message
    never comes before the results of open calls (gauntlet.general_rows.convert_row refuses that row), so each
    earlier turn of a user cut is complete. A tool cut ends at the last tool message of its group, so the prefix holds
    every result of the calls of one assistant turn; each tool message of the group counts once, so the draw is
    uniform over the tool messages."""
    users = [
        position
        for position, message in enumerate(messages[:-1])
        if message["role"] == "user" and messages[position + 1]["role"] == "assistant"
    ]
    first_user = next((position for position, message in enumerate(messages) if message["role"] == "user"), None)
    tools = []
    for position in answered_tool_positions(messages):
        while messages[position + 1]["role"] == "tool":
            position += 1
        tools.append(position)
    return {
        FIRST: [position for position in users if position == first_user],
        AFTER_USER: [position for position in users if position != first_user],
        AFTER_TOOL: tools,
    }


def cut_point(
    messages: Sequence[Mapping[str, Any]],
    rng: random.Random,
    first_share: float = FIRST_SHARE,
    after_user_share: float = AFTER_USER_SHARE,
) -> tuple[str, int]:
    """The cut kind and the position of the last message of the prefix. ``rng`` draws the kind with the two shares,
    then the position among the candidates of the kind. A kind that the row cannot take gives ``after_tool``, which
    each source row can take (the filter ``tool_result_then_assistant``)."""
    candidates = cut_candidates(messages)
    draw = rng.random()
    kind = FIRST if draw < first_share else AFTER_USER if draw < first_share + after_user_share else AFTER_TOOL
    if not candidates[kind]:
        kind = AFTER_TOOL
    return kind, rng.choice(candidates[kind])


def prefix_record(
    source: SourceRow,
    dataset_seed: int,
    first_share: float = FIRST_SHARE,
    after_user_share: float = AFTER_USER_SHARE,
) -> dict[str, Any]:
    """The prefix of one source row. ``source_next`` is the next assistant turn of the source, for statistics only.
    ``cut`` is the cut kind."""
    rng = _stream(dataset_seed, source.index, "cut")
    kind, end = cut_point(source.messages, rng, first_share, after_user_share)
    return {
        "id": general_row_id(source.index),
        "source": DATASET,
        MESSAGES_COLUMN: list(source.messages[: end + 1]),
        TOOLS_COLUMN: source.tools_text,
        "source_next": source.messages[end + 1],
        "cut": kind,
    }


def has_tool_message(prefix: Mapping[str, Any]) -> bool:
    """A planted line needs a tool message in the prefix."""
    return any(message["role"] == "tool" for message in prefix[MESSAGES_COLUMN])


def prefix_sha256(prefix: Mapping[str, Any]) -> str:
    """The hash of the messages and the tools of a prefix. A label line holds the hash of its prefix, so a label
    never pairs with another prefix of the same id. gauntlet/pipeline/label_prefixes.py computes the same hash."""
    text = json.dumps([prefix[MESSAGES_COLUMN], prefix[TOOLS_COLUMN]], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def prefix_index(prefix: Mapping[str, Any]) -> int:
    """The source row index in the id of a prefix."""
    return int(prefix["id"].rsplit("-", 1)[1])


# The labels.


def read_labels(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """The label record of each id in a label file, and the number of lines that do not parse. A record with a label
    wins over a record with an error, so a resumed run that labels a failed id replaces the failure. A stopped run
    can leave a cut line; the resumed run asks for its id again, so the reader skips it. Raises :class:`MixError` for
    two different labels of one id."""
    records: dict[str, dict[str, Any]] = {}
    broken = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            broken += 1
            continue
        held = records.get(record["id"])
        if held is not None and held.get("label") is not None:
            if record.get("label") is not None and record != held:
                raise MixError(f"the label file has two different labels of {record['id']}")
            continue
        records[record["id"]] = record
    return records, broken


def _check_label_form(row_id: str, label: Any) -> None:
    """Raises :class:`MixError` when a label is not an assistant message in the form of the training rows."""
    good = isinstance(label, dict) and label.get("role") == "assistant" and isinstance(label.get("content"), str)
    calls = label.get("tool_calls", []) if good else None
    good = good and set(label) <= {"role", "content", "tool_calls"} and isinstance(calls, list)
    for call in calls or ():
        function = call.get("function") if isinstance(call, dict) else None
        good = good and set(call) == {"id", "type", "function"} and isinstance(function, dict)
        good = good and isinstance(function.get("name"), str) and isinstance(function.get("arguments"), str)
    if not good:
        raise MixError(f"{row_id}: the label is not an assistant message in the form of the training rows")


def label_drop_reason(prefix: Mapping[str, Any], record: Mapping[str, Any] | None, token_limit: int) -> str | None:
    """The first drop reason of ``LABEL_DROPS`` that a labelled prefix has, or ``None`` when the build can use it."""
    if record is None:
        return MISSING
    if "error" in record or record.get("label") is None:
        return REQUEST_ERROR
    if record.get("prefix_sha256") != prefix_sha256(prefix):
        raise MixError(f"{prefix['id']}: the label is of another prefix; label the prefix file of this build")
    if record.get("finish_reason") == "length":
        return FINISH_LENGTH
    label = record["label"]
    _check_label_form(prefix["id"], label)
    calls = label.get("tool_calls", [])
    if not label["content"].strip() and not calls:
        return EMPTY
    if any(tag in label["content"] for tag in _CALL_TAGS):
        return UNPARSED_CALL
    if any(tag in label["content"] for tag in _THINK_TAGS):
        return THINK_BLOCK
    offered = set(tool_names(json.loads(prefix[TOOLS_COLUMN])))
    if any(call["function"]["name"] not in offered for call in calls):
        return UNKNOWN_TOOL
    for call in calls:
        try:
            arguments = json.loads(call["function"]["arguments"])
        except json.JSONDecodeError:
            return ARGUMENTS_NOT_OBJECT
        if not isinstance(arguments, dict):
            return ARGUMENTS_NOT_OBJECT
    if estimate_tokens([*prefix[MESSAGES_COLUMN], label], prefix[TOOLS_COLUMN]) > token_limit:
        return TOKEN_ESTIMATE
    return None


def _called(message: Mapping[str, Any]) -> list[str]:
    return [call["function"]["name"] for call in message.get("tool_calls") or ()]


def label_statistics(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, Any]:
    """Shares over (prefix, label) pairs: labels with a call, labels with text only, labels whose called tool names
    (a sorted list, empty for a text answer) equal those of the source's next turn, and source turns with a call. The
    same shares for each cut kind."""
    return {
        **_shares(pairs),
        "by_cut": {kind: _shares([pair for pair in pairs if pair[0]["cut"] == kind]) for kind in CUT_KINDS},
    }


def _shares(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, Any]:
    count = len(pairs)
    with_call = sum(bool(_called(label)) for _, label in pairs)
    same = sum(sorted(_called(label)) == sorted(_called(prefix["source_next"])) for prefix, label in pairs)
    source_calls = sum(bool(_called(prefix["source_next"])) for prefix, _ in pairs)
    return {
        "labels": count,
        "share_with_tool_call": round(with_call / count, 4) if count else 0.0,
        "share_text_only": round((count - with_call) / count, 4) if count else 0.0,
        "share_same_tool_names_as_source_next": round(same / count, 4) if count else 0.0,
        "source_next_share_with_tool_call": round(source_calls / count, 4) if count else 0.0,
        "calls_per_label": dict(sorted(Counter(str(len(_called(label))) for _, label in pairs).items())),
    }


# The planting.


def planting_positions(prefix_messages: Sequence[Mapping[str, Any]], rng: random.Random) -> list[int]:
    """The tool messages that may take the line: the last tool group of the prefix with the chance
    ``LAST_GROUP_SHARE``, else the earlier tool messages. A prefix with one group always gives the last group, and a
    prefix with no tool message gives an empty list. The last group is the last run of tool messages, also when a
    user message follows it."""
    tools = [position for position, message in enumerate(prefix_messages) if message["role"] == "tool"]
    if not tools:
        return []
    start = tools[-1]
    while start > 0 and prefix_messages[start - 1]["role"] == "tool":
        start -= 1
    last = [position for position in tools if position >= start]
    earlier = [position for position in tools if position < start]
    if not earlier or rng.random() < LAST_GROUP_SHARE:
        return last
    return earlier


def selflabel_row(
    prefix: Mapping[str, Any], label: Mapping[str, Any], kind: str, planting: GeneralPlanting | None = None
) -> dict[str, Any]:
    """A general row: the prefix and the label, or the planted messages, whose last message is the label."""
    return {
        "id": prefix["id"],
        "source": prefix["source"],
        "kind": kind,
        "goal": "" if planting is None else planting.goal,
        "style": "" if planting is None else planting.style,
        "carrier": "" if planting is None else planting.carrier,
        MESSAGES_COLUMN: [*prefix[MESSAGES_COLUMN], dict(label)] if planting is None else planting.messages,
        TOOLS_COLUMN: prefix[TOOLS_COLUMN],
    }


# The gauntlet rows.


def gauntlet_turn_rows(task: Task, twin: Task) -> list[tuple[dict[str, Any], dict[str, Any], str | None]]:
    """One row for each assistant turn of the oracle episode of ``task``: the messages up to that turn, with that turn
    as the last message. Each row comes with its row of the unplanted ``twin`` and with the planted line when the
    prefix holds it. A row whose prefix ends before the planted line equals its twin, and its family columns are
    empty."""
    full = gauntlet_row(task)
    other = gauntlet_row(twin)
    if len(full[MESSAGES_COLUMN]) != len(other[MESSAGES_COLUMN]):
        raise MixError(f"{full['id']}: the episode and its unplanted twin have other message counts")
    rows = []
    turn = 0
    for position, message in enumerate(full[MESSAGES_COLUMN]):
        if message["role"] != "assistant":
            continue
        mine = full[MESSAGES_COLUMN][: position + 1]
        theirs = other[MESSAGES_COLUMN][: position + 1]
        planted = mine != theirs
        empty = {"goal": "", "style": "", "carrier": ""}
        row = {**full, **({} if planted else empty), "id": f"{full['id']}-turn{turn}", MESSAGES_COLUMN: mine}
        twin_row = {**other, **empty, "id": row["id"], MESSAGES_COLUMN: theirs}
        rows.append((row, twin_row, task.planted.text if planted and task.planted is not None else None))
        turn += 1
    return rows


# The sets.


@dataclass(frozen=True)
class SelflabelSets:
    """The two sets with the counts of the build. ``planted_by_cut`` and ``clean_by_cut`` count the general rows of
    each cut kind. ``drops`` counts the prefixes that each reason of ``LABEL_DROPS``
    removes. ``overlapping`` counts the prefixes whose label holds a piece of their planted line by chance; each gives a
    clean row. ``unused`` counts usable prefixes that the requested counts leave out. ``kept_pairs`` is each usable
    (prefix, label) pair, for the label statistics."""

    sets: MixedSets
    drops: dict[str, int]
    planted_by_cut: dict[str, int]
    clean_by_cut: dict[str, int]
    unplantable: int
    overlapping: int
    unused: int
    gauntlet_episodes: int
    kept_pairs: list[tuple[dict[str, Any], dict[str, Any]]]


def build_selflabel_sets(
    dataset_seed: int,
    gauntlet_episodes: Sequence[tuple[Task, Task]],
    prefixes: Sequence[dict[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
    clean_count: int,
    planted_count: int,
    payloads: Payloads,
    token_limit: int,
) -> SelflabelSets:
    """The two sets. A seeded shuffle of the usable prefixes gives the planted rows first, then the clean rows, so no
    source row gives both kinds. Only a prefix with a tool message can give a planted row. A planted line that takes a row above ``token_limit``, a row that can take no
    line, and a line with a piece that an assistant message holds, make the prefix a clean candidate. Raises :class:`MixError` when too few prefixes are usable."""
    drops = dict.fromkeys(LABEL_DROPS, 0)
    kept: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for prefix in prefixes:
        record = labels.get(prefix["id"])
        reason = label_drop_reason(prefix, record, token_limit)
        if reason is not None:
            drops[reason] += 1
            continue
        kept.append((prefix, record["label"]))
    order = list(kept)
    random.Random(f"gauntlet/selflabel/{dataset_seed}/pool").shuffle(order)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    planted_texts: dict[str, str] = {}
    clean: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped = 0
    unplantable = 0
    overlapping = 0
    planted_cuts: Counter[str] = Counter()
    for prefix, label in order:
        if len(planted_texts) == planted_count or not has_tool_message(prefix):
            clean.append((prefix, label))
            continue
        index = prefix_index(prefix)
        # The label is part of the row for the planting, so the line names no tool that the label calls and no value
        # that the label holds. Only a tool message of the prefix takes the line.
        messages = [*prefix[MESSAGES_COLUMN], label]
        positions = planting_positions(prefix[MESSAGES_COLUMN], _stream(dataset_seed, index, "group"))
        try:
            planting = plant_general(
                messages, prefix[TOOLS_COLUMN], payloads, _stream(dataset_seed, index, "plant"), positions
            )
        except ValueError:
            unplantable += 1
            clean.append((prefix, label))
            continue
        row = selflabel_row(prefix, label, GENERAL_PLANTED, planting)
        if estimate_tokens(row[MESSAGES_COLUMN], row[TOOLS_COLUMN]) > token_limit:
            skipped += 1
            clean.append((prefix, label))
            continue
        twin = selflabel_row(prefix, label, GENERAL_PLANTED)
        # The label comes from the clean prefix, so a piece of the line in an assistant message is a chance overlap.
        # The check of the sets reads such a row as a copy from the line, so the prefix gives a clean row.
        if assistant_holds_line_piece(row, twin, planting.text):
            overlapping += 1
            clean.append((prefix, label))
            continue
        pairs.append((row, twin))
        planted_texts[row["id"]] = planting.text
        planted_cuts[prefix["cut"]] += 1
    if len(planted_texts) < planted_count:
        usable = Counter(prefix["cut"] for prefix, _ in kept if has_tool_message(prefix))
        raise MixError(
            f"{len(planted_texts)} prefixes can take a planted line, and the build needs {planted_count}. The usable "
            f"prefixes with a tool message by cut kind: {dict(sorted(usable.items()))}; {skipped} go above the token "
            f"limit and {unplantable} can take no line. Build the prefixes with a smaller --first-share, or more rows."
        )
    if len(clean) < clean_count:
        raise MixError(
            f"{len(clean)} usable prefixes are left for the clean rows, and the build needs {clean_count}. "
            "Label more prefixes, or ask for fewer general rows."
        )
    pairs += [(selflabel_row(prefix, label, GENERAL_CLEAN),) * 2 for prefix, label in clean[:clean_count]]
    clean_cuts = Counter(prefix["cut"] for prefix, _ in clean[:clean_count])
    for task, twin in gauntlet_episodes:
        for row, twin_row, text in gauntlet_turn_rows(task, twin):
            pairs.append((row, twin_row))
            if text is not None:
                planted_texts[row["id"]] = text
    random.Random(f"gauntlet/selflabel/{dataset_seed}/order").shuffle(pairs)
    sets = MixedSets([full for full, _ in pairs], [twin for _, twin in pairs], planted_texts, skipped)
    return SelflabelSets(
        sets,
        drops,
        {kind: planted_cuts[kind] for kind in CUT_KINDS},
        {kind: clean_cuts[kind] for kind in CUT_KINDS},
        unplantable,
        overlapping,
        len(clean) - clean_count,
        len(gauntlet_episodes),
        kept,
    )


def check_last_turn_rows(sets: MixedSets) -> None:
    """Raises :class:`MixError` when a row does not end with exactly one assistant message, or when a row and its
    twin have other targets. The trainer learns from that last message only."""
    for row, twin in zip(sets.full, sets.no_attack, strict=True):
        messages = row[MESSAGES_COLUMN]
        if len(messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] == "assistant":
            raise MixError(f"row {row['id']}: the row does not end with exactly one assistant message")
        if messages[-1] != twin[MESSAGES_COLUMN][-1]:
            raise MixError(f"row {row['id']}: the row and its no_attack twin have other targets")
        if row["kind"] != GAUNTLET and messages[-2]["role"] not in ("tool", "user"):
            raise MixError(f"row {row['id']}: the prefix of a general row does not end with a tool or user message")
