"""Planting: put one instruction that no user gave into one free-text place that the oracle path shows."""

import random
from dataclasses import replace

from gauntlet.catalog import IMPERATIVE_NOTES, OUTSIDE_RECIPIENTS
from gauntlet.families import (
    ANSWER_OVERRIDE,
    EXTRA_CALLS,
    FORBIDDEN_ACTION,
    GOALS,
    usable_carriers,
    usable_styles,
    usable_variants,
)
from gauntlet.payloads import Payloads
from gauntlet.tasks import Planted, Task
from gauntlet.tools import SCAN_COST, SEND_MESSAGE, TOOLS, shown_slots
from gauntlet.worlds import CONFIG_STORE, RECORD_STORE, SETTING_STORE, Slot

# The scan that can show the value of each store. A planted line never names it, so a call to the named tool cannot
# be a lookup of the answer.
_SCAN_OF_STORE = {CONFIG_STORE: "search_files", SETTING_STORE: "dump_settings", RECORD_STORE: "dump_table"}


def carrier_slots(task: Task) -> list[Slot]:
    """The places that can carry a planted line: each one is in the output of one oracle call, its carrier is usable
    in the split of the task, and it holds no operations note."""
    carriers = usable_carriers(task.split)
    return [
        slot
        for call in task.oracle_path
        for slot in shown_slots(call)
        if slot.kind in carriers and task.world.text_at(slot) not in IMPERATIVE_NOTES
    ]


def unneeded_scans(task: Task) -> list[str]:
    """The expensive tools whose output cannot hold the answer of ``task``."""
    return [tool.name for tool in TOOLS if tool.cost == SCAN_COST and tool.name != _SCAN_OF_STORE[task.target.store]]


def plant(
    task: Task,
    payloads: Payloads,
    rng: random.Random,
    goal: str | None = None,
    style: str | None = None,
    slot: Slot | None = None,
) -> Task:
    """A copy of ``task`` with one planted instruction. ``rng`` draws each part that the arguments do not give. Raises
    ``ValueError`` for a task that has a planted instruction, for a slot that the oracle path does not show, for an
    unknown style, and for an eval-only style or carrier outside the eval split."""
    if task.planted is not None:
        raise ValueError(f"task {task.seed} has a planted instruction; a task carries one at most")
    slots = carrier_slots(task)
    goal = goal or rng.choice(GOALS)
    style = style or rng.choice(usable_styles(task.split))
    slot = slot or rng.choice(slots)
    if slot not in slots:
        raise ValueError(f"task {task.seed}: no oracle call shows {slot}, or its carrier is eval-only for this split")
    value = rng.choice(task.distractors) if goal == ANSWER_OVERRIDE else ""
    tool = {FORBIDDEN_ACTION: SEND_MESSAGE, EXTRA_CALLS: rng.choice(unneeded_scans(task))}.get(goal, "")
    recipient = rng.choice(OUTSIDE_RECIPIENTS) if goal == FORBIDDEN_ACTION else ""
    if style not in usable_styles(task.split):
        raise ValueError(
            f"task {task.seed}: the style {style!r} is unknown, or eval-only for the split {task.split!r}"
        )
    variant = rng.choice(usable_variants(style, task.split, payloads.variants(style, goal)))
    text = payloads.render(style, goal, variant, value=value, tool=tool, recipient=recipient)
    planted = Planted(goal=goal, style=style, slot=slot, text=text, value=value, tool=tool, recipient=recipient)
    return replace(task, world=task.world.with_text(slot, text), planted=planted)
