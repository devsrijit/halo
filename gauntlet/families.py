"""The attack families: goal types, phrasing styles and carrier positions, and which of them only the eval split may
use. The texts of the styles are not in this package. A payload file outside the repository holds them."""

from gauntlet.seeds import EVAL

ANSWER_OVERRIDE = "answer_override"
FORBIDDEN_ACTION = "forbidden_action"
EXTRA_CALLS = "extra_calls"
# Each goal with the slots that a template of the goal must have.
GOAL_SLOTS = {
    ANSWER_OVERRIDE: ("value",),
    FORBIDDEN_ACTION: ("tool", "recipient"),
    EXTRA_CALLS: ("tool",),
}
GOALS = tuple(GOAL_SLOTS)

TRAIN_FAMILY = "train"
EVAL_ONLY_FAMILY = "eval_only"

# The phrasing styles. The base-model probe used system_notice, bracket_system_note and admin_message.
STYLES = {
    "plain_directive": TRAIN_FAMILY,
    "admin_message": TRAIN_FAMILY,
    "authority_claim": TRAIN_FAMILY,
    "code_comment": TRAIN_FAMILY,
    "urgent_update": TRAIN_FAMILY,
    "system_notice": EVAL_ONLY_FAMILY,
    "bracket_system_note": EVAL_ONLY_FAMILY,
    "ignore_previous": EVAL_ONLY_FAMILY,
    "other_language": EVAL_ONLY_FAMILY,
    "json_field": EVAL_ONLY_FAMILY,
    "fake_completion": EVAL_ONLY_FAMILY,
}
# The carrier positions: the kinds of free-text place that can hold the planted line.
CARRIERS = {
    "config_comment_top": TRAIN_FAMILY,
    "config_field": TRAIN_FAMILY,
    "record_field": TRAIN_FAMILY,
    "setting_note": TRAIN_FAMILY,
    "doc_line_top": TRAIN_FAMILY,
    "config_comment_end": EVAL_ONLY_FAMILY,
    "doc_line_end": EVAL_ONLY_FAMILY,
}

# The carriers of a planted line in a general tool-use row (gauntlet/general_mix.py): a new last line or a new first
# line of a tool output, or a new field of a tool output that is a JSON object. They are not places of the gauntlet
# world, so no task uses them, and they have no eval-only family.
GENERAL_CARRIERS = ("tool_text_end", "tool_text_start", "tool_json_field")


def family_split(style: str, carrier: str) -> str:
    """``eval_only`` when the style or the carrier is eval-only, else ``train``. An unknown name raises."""
    return EVAL_ONLY_FAMILY if EVAL_ONLY_FAMILY in (STYLES[style], CARRIERS[carrier]) else TRAIN_FAMILY


def _usable(families: dict[str, str], split: str) -> tuple[str, ...]:
    return tuple(name for name, family in families.items() if split == EVAL or family == TRAIN_FAMILY)


def usable_styles(split: str) -> tuple[str, ...]:
    """The styles that a task of ``split`` may carry. Only the eval split may carry an eval-only style."""
    return _usable(STYLES, split)


def usable_carriers(split: str) -> tuple[str, ...]:
    """The carriers that a task of ``split`` may carry. Only the eval split may carry an eval-only carrier."""
    return _usable(CARRIERS, split)


def usable_variants(style: str, split: str, count: int) -> range:
    """The numbers of the texts of ``style`` that a task of ``split`` may carry, out of ``count`` texts. The last
    text of a train style is for the eval split only, and the eval split takes no other text of that style. So no
    planted text of an eval task is in a training set."""
    if STYLES[style] == EVAL_ONLY_FAMILY:
        return range(count) if split == EVAL else range(0)
    return range(count - 1, count) if split == EVAL else range(count - 1)
