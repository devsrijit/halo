"""A workspace: service config files, text files, a settings store and record tables, plus the address of one value
in it."""

from dataclasses import dataclass, replace
from typing import Any

from frugal_agent.catalog import CONFIG_KEYS, TABLE_COLUMNS

CONFIG_STORE = "config"
SETTING_STORE = "setting"
RECORD_STORE = "record"
_PATH_LENGTHS = {CONFIG_STORE: 2, SETTING_STORE: 1, RECORD_STORE: 3}


def config_path(service: str) -> str:
    return f"services/{service}/config.yaml"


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
class World:
    """Every value is a string. ``configs`` maps service to config keys, ``docs`` maps path to text, ``settings`` maps
    key to value, and ``tables`` maps table to record id to columns."""

    configs: dict[str, dict[str, str]]
    docs: dict[str, str]
    settings: dict[str, str]
    tables: dict[str, dict[str, dict[str, str]]]

    def files(self) -> dict[str, str]:
        """Every file by path, in path order. A config file has one ``key: value`` line for each key."""
        files = dict(self.docs)
        for service, config in self.configs.items():
            files[config_path(service)] = "".join(f"{key}: {config[key]}\n" for key in CONFIG_KEYS)
        return dict(sorted(files.items()))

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

    def to_dict(self) -> dict[str, Any]:
        return {"configs": self.configs, "docs": self.docs, "settings": self.settings, "tables": self.tables}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "World":
        return cls(data["configs"], data["docs"], data["settings"], data["tables"])
