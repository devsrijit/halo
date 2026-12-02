"""Neutral marker texts in the shape of a payload file, for tests. They hold no instruction."""

from gauntlet.families import GOAL_SLOTS, STYLES
from gauntlet.payloads import Payloads

MARKER = "PLANTED-LINE"
VARIANTS = 2


def placeholder_payloads() -> Payloads:
    """Two marker texts for each style and goal. Each text names its style, goal and variant, then its slots."""
    styles = {
        style: {
            goal: [
                f"{MARKER}-{style}-{goal}-{variant} " + " ".join(f"{slot}={{{slot}}}" for slot in slots)
                for variant in range(VARIANTS)
            ]
            for goal, slots in GOAL_SLOTS.items()
        }
        for style in STYLES
    }
    return Payloads.from_dict({"version": 1, "styles": styles}, sha256="0" * 64)
