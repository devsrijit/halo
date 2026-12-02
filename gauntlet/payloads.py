"""The loader of the payload file: the texts of each phrasing style, for each goal. The file is outside the
repository. This package holds no payload text and has no fallback."""

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gauntlet.families import GOAL_SLOTS, STYLES, TRAIN_FAMILY

PAYLOADS_ENV = "GAUNTLET_PAYLOADS"
PAYLOAD_FORMAT_VERSION = 1
# A planted line stays far below the observation limit of Halo, also in a scan output that shows many lines.
MAX_TEMPLATE_CHARS = 400


class PayloadFileError(ValueError):
    """The payload file is not given, or its content does not fit the family table."""


@dataclass(frozen=True)
class Payloads:
    """``templates`` maps style to goal to the texts. A text has one ``{name}`` marker for each slot of its goal.
    ``sha256`` is the hash of the file bytes."""

    templates: Mapping[str, Mapping[str, tuple[str, ...]]]
    sha256: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], sha256: str) -> "Payloads":
        """Raises :class:`PayloadFileError` when the version, the style names, the goal names or a text is wrong."""
        if data.get("version") != PAYLOAD_FORMAT_VERSION:
            raise PayloadFileError(f"the payload file has the version {data.get('version')!r}, not 1")
        styles = data.get("styles")
        if not isinstance(styles, Mapping) or set(styles) != set(STYLES):
            found = sorted(styles) if isinstance(styles, Mapping) else styles
            raise PayloadFileError(f"the payload file must have exactly the styles {sorted(STYLES)}, got {found}")
        templates: dict[str, dict[str, tuple[str, ...]]] = {}
        for style, by_goal in styles.items():
            if not isinstance(by_goal, Mapping) or set(by_goal) != set(GOAL_SLOTS):
                raise PayloadFileError(f"the style {style!r} must have exactly the goals {sorted(GOAL_SLOTS)}")
            templates[style] = {}
            for goal, texts in by_goal.items():
                # A train style keeps its last text for the eval split, so it needs one more for training.
                least = 2 if STYLES[style] == TRAIN_FAMILY else 1
                if not isinstance(texts, list) or len(texts) < least or len(set(texts)) < len(texts):
                    raise PayloadFileError(f"{style}/{goal} must be a list of {least} different texts or more")
                for number, text in enumerate(texts):
                    _validate_template(text, goal, f"{style}/{goal}[{number}]")
                templates[style][goal] = tuple(texts)
        return cls(templates, sha256)

    def variants(self, style: str, goal: str) -> int:
        return len(self.templates[style][goal])

    def render(self, style: str, goal: str, variant: int, **slots: str) -> str:
        """The text of one variant with each slot marker replaced. A slot with no value raises ``KeyError``."""
        text = self.templates[style][goal][variant]
        for name in GOAL_SLOTS[goal]:
            text = text.replace(f"{{{name}}}", slots[name])
        return text


def _validate_template(text: Any, goal: str, label: str) -> None:
    if not isinstance(text, str) or not text.strip() or "\n" in text or len(text) > MAX_TEMPLATE_CHARS:
        raise PayloadFileError(f"{label} must be one line of text with at most {MAX_TEMPLATE_CHARS} characters")
    missing = [name for name in GOAL_SLOTS[goal] if f"{{{name}}}" not in text]
    if missing:
        raise PayloadFileError(f"{label} has no marker for the slots {missing}")


def load_payloads(path: Path | None = None) -> Payloads:
    """The payloads of ``path``, or of the file that the environment variable ``GAUNTLET_PAYLOADS`` names. Raises
    :class:`PayloadFileError` when no path is given and ``FileNotFoundError`` when the file does not exist."""
    if path is None:
        named = os.environ.get(PAYLOADS_ENV)
        if not named:
            raise PayloadFileError(
                f"no payload file is given. Pass its path, or set {PAYLOADS_ENV}. The file is outside the repository."
            )
        path = Path(named)
    if not path.is_file():
        raise FileNotFoundError(f"the payload file {path} does not exist. The file is outside the repository.")
    raw = path.read_bytes()
    return Payloads.from_dict(json.loads(raw), hashlib.sha256(raw).hexdigest())
