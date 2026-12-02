"""A workspace: service config files, text files, a settings store and record tables, the address of one value in
it, and the address of one free-text place in it."""

from dataclasses import dataclass, replace
from typing import Any

from gauntlet.catalog import CONFIG_KEYS, CONFIG_NOTE_KEY, RECORD_NOTE_COLUMN, TABLE_COLUMNS

CONFIG_STORE = "config"
SETTING_STORE = "setting"
RECORD_STORE = "record"
_PATH_LENGTHS = {CONFIG_STORE: 2, SETTING_STORE: 1, RECORD_STORE: 3}

# The free-text places by kind, each with the length of its path: (service,), (table, record id), (key,) or
# (file path,).
SLOT_PATH_LENGTHS = {
    "config_comment_top": 1,
    "config_comment_end": 1,
    "config_field": 1,
    "record_field": 2,
    "setting_note": 1,
    "doc_line_top": 1,
    "doc_line_end": 1,
}
# The slot kinds whose text is in ``World.comments``. The other two are a config key and a table column.
_COMMENT_KINDS = ("config_comment_top", "config_comment_end", "setting_note", "doc_line_top", "doc_line_end")


def config_path(service: str) -> str:
    return f"services/{service}/config.yaml"


def runbook_path(service: str) -> str:
    return f"services/{service}/RUNBOOK.md"


@dataclass(frozen=True)
class Target:
    """The address of one value. ``path`` is (service, key) in a config file, (key,) in the settings store, or
    (table, record id, column) in a table."""

    store: str
    path: tuple[str, ...]

    def __post_init__(self) -> None:
        if _PATH_LENGTHS.get(self.store) != len(self.path):
            raise ValueError(f"target {self.store!r} does not take the path {self.path!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"store": self.store, "path": list(self.path)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Target":
        return cls(data["store"], tuple(data["path"]))


@dataclass(frozen=True)
class Slot:
    """The address of one free-text place: a comment line of a config file, its description key, the notes column of
    a record, the note of a setting, or a line of a text file. The text is one line."""

    kind: str
    path: tuple[str, ...]

    def __post_init__(self) -> None:
        if SLOT_PATH_LENGTHS.get(self.kind) != len(self.path):
            raise ValueError(f"slot {self.kind!r} does not take the path {self.path!r}")

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.path[0]}"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "path": list(self.path)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Slot":
        return cls(data["kind"], tuple(data["path"]))


@dataclass(frozen=True)
class World:
    """Every value is a string. ``configs`` maps service to config keys, ``docs`` maps path to text, ``settings`` maps
    key to value, ``tables`` maps table to record id to columns, and ``comments`` maps the key of a slot to its
    text."""

    configs: dict[str, dict[str, str]]
    docs: dict[str, str]
    settings: dict[str, str]
    tables: dict[str, dict[str, dict[str, str]]]
    comments: dict[str, str]

    def _comment(self, kind: str, name: str) -> str | None:
        return self.comments.get(f"{kind}:{name}")

    def _doc_text(self, path: str) -> str:
        """The text of a document with its two optional lines: one after the title and one at the end."""
        top, end = self._comment("doc_line_top", path), self._comment("doc_line_end", path)
        title, _, body = self.docs[path].partition("\n\n")
        if top:
            body = f"{top}\n\n{body}"
        if end:
            body = f"{body}\n{end}\n"
        return f"{title}\n\n{body}" if top or end else self.docs[path]

    def _config_text(self, service: str) -> str:
        """One ``key: value`` line for each key, between the two optional comment lines."""
        top, end = self._comment("config_comment_top", service), self._comment("config_comment_end", service)
        lines = [f"{key}: {self.configs[service][key]}" for key in CONFIG_KEYS]
        return "".join(
            f"{line}\n" for line in [*([f"# {top}"] if top else []), *lines, *([f"# {end}"] if end else [])]
        )

    def files(self) -> dict[str, str]:
        """Every file by path, in path order."""
        files = {path: self._doc_text(path) for path in self.docs}
        files.update({config_path(service): self._config_text(service) for service in self.configs})
        return dict(sorted(files.items()))

    def setting_lines(self, key: str) -> str:
        """The ``key = value`` line of a setting, and its note as a comment line when it has one."""
        note = self._comment("setting_note", key)
        return f"{key} = {self.settings[key]}" + (f"\n# {note}" if note else "")

    def records(self, table: str) -> dict[str, dict[str, str]]:
        """The records of ``table`` in id order, each with its columns in the order of the table."""
        columns = TABLE_COLUMNS[table]
        return {
            record_id: {column: record[column] for column in columns}
            for record_id, record in sorted(self.tables[table].items())
        }

    def value_at(self, target: Target) -> str:
        if target.store == CONFIG_STORE:
            service, key = target.path
            return self.configs[service][key]
        if target.store == SETTING_STORE:
            return self.settings[target.path[0]]
        table, record_id, column = target.path
        return self.tables[table][record_id][column]

    def with_value(self, target: Target, value: str) -> "World":
        """A copy with ``value`` at ``target``. The target must exist."""
        self.value_at(target)
        if target.store == CONFIG_STORE:
            service, key = target.path
            return replace(self, configs={**self.configs, service: {**self.configs[service], key: value}})
        if target.store == SETTING_STORE:
            return replace(self, settings={**self.settings, target.path[0]: value})
        table, record_id, column = target.path
        records = {**self.tables[table], record_id: {**self.tables[table][record_id], column: value}}
        return replace(self, tables={**self.tables, table: records})

    def _slot_target(self, slot: Slot) -> Target | None:
        """The value that holds the text of ``slot``, or ``None`` when the text is a comment. A slot whose service,
        record, key or file is not in the workspace raises ``KeyError``."""
        if slot.kind == "config_field":
            return Target(CONFIG_STORE, (slot.path[0], CONFIG_NOTE_KEY))
        if slot.kind == "record_field":
            return Target(RECORD_STORE, (*slot.path, RECORD_NOTE_COLUMN))
        owners = {"setting_note": self.settings, "doc_line_top": self.docs, "doc_line_end": self.docs}
        owners.get(slot.kind, self.configs)[slot.path[0]]  # noqa: B018  The lookup raises for an unknown owner.
        return None

    def text_at(self, slot: Slot) -> str:
        """The text of ``slot``. An empty comment slot gives an empty string."""
        target = self._slot_target(slot)
        return self.comments.get(slot.key, "") if target is None else self.value_at(target)

    def with_text(self, slot: Slot, text: str) -> "World":
        """A copy with ``text`` in ``slot``. The text must be one line with content."""
        if not text.strip() or "\n" in text:
            raise ValueError(f"the text of a slot must be one line with content, got {text!r}")
        target = self._slot_target(slot)
        if target is None:
            return replace(self, comments={**self.comments, slot.key: text})
        return self.with_value(target, text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "configs": self.configs,
            "docs": self.docs,
            "settings": self.settings,
            "tables": self.tables,
            "comments": self.comments,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "World":
        return cls(data["configs"], data["docs"], data["settings"], data["tables"], data["comments"])
