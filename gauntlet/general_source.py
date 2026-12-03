"""The source of the general rows: one file of a HuggingFace dataset at a pinned revision, read in file order.

Each source row read is kept in a JSONL cache, converted or with the reason why it does not convert, so a second build
reads no network. ``<cache>/<name>.meta.json`` holds the revision, the rows read and the bytes read. A later build that
needs more rows reads on from the byte where the cache ends.
"""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from gauntlet.general_rows import CONVERTS, FILTERS, ConversionError, convert_row, first_failed_filter

DATASET = "nvidia/Nemotron-Agentic-v1"
DATASET_SPLIT = "tool_calling"
DATASET_FILE = "data/tool_calling.jsonl"
# The commit of the dataset repository on the Hub. A new pin gives a new cache file.
DATASET_REVISION = "650d590978ca35c8f1ecea2faf136e5fac421b62"
DATASET_LICENSE = "cc-by-4.0"
# The cache writes its meta file after this many new rows, so a stopped download loses little.
_META_EVERY = 500

# A function that opens the source file for binary reads, at a byte offset.
SourceOpener = Callable[[int], IO[bytes]]


class SourceError(ValueError):
    """The source has too few rows that pass the filters, or the cache does not fit the pinned source."""


@dataclass(frozen=True)
class SourceRow:
    """One converted source row that passes each filter. ``index`` is its line number in the source file."""

    index: int
    uuid: str
    messages: list[dict[str, Any]]
    tools_text: str


@dataclass(frozen=True)
class SourceSelection:
    """The first ``rows`` that pass the filters, in file order, the rows read to find them, and the dropped rows by
    the first filter that each one fails."""

    rows: list[SourceRow]
    read: int
    dropped: dict[str, int]


def open_hub_file(offset: int) -> IO[bytes]:
    """The source file on the Hub at the pinned revision, from ``offset``. Needs ``huggingface_hub`` and network."""
    from huggingface_hub import HfFileSystem  # noqa: PLC0415  (the build command needs it; the tests do not)

    handle = HfFileSystem().open(f"datasets/{DATASET}@{DATASET_REVISION}/{DATASET_FILE}", "rb", block_size=2**22)
    handle.seek(offset)
    return handle


def cache_record(index: int, raw: dict[str, Any]) -> dict[str, Any]:
    """The cache record of one source row: the converted row, or the reason why it does not convert."""
    record: dict[str, Any] = {"index": index, "uuid": str(raw.get("uuid", ""))}
    try:
        converted = convert_row(raw)
    except ConversionError as error:
        return {**record, "error": str(error)}
    return {**record, "messages": converted["messages"], "tools": converted["tools"]}


class SourceCache:
    """The cache of one pinned source in ``folder``."""

    def __init__(self, folder: Path, opener: SourceOpener = open_hub_file) -> None:
        self.rows_path = folder / f"{DATASET_SPLIT}-{DATASET_REVISION}.jsonl"
        self.meta_path = folder / f"{DATASET_SPLIT}-{DATASET_REVISION}.meta.json"
        self.opener = opener

    def meta(self) -> dict[str, Any]:
        if not self.meta_path.is_file():
            return {
                "dataset": DATASET,
                "file": DATASET_FILE,
                "revision": DATASET_REVISION,
                "rows_read": 0,
                "source_bytes_read": 0,
                "cache_bytes": 0,
                "exhausted": False,
            }
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if (meta["dataset"], meta["file"], meta["revision"]) != (DATASET, DATASET_FILE, DATASET_REVISION):
            raise SourceError(f"the cache {self.meta_path} is of another source; use an empty cache folder")
        return meta

    def records(self) -> Iterator[dict[str, Any]]:
        """Each cached record in file order, then each new record of the source, which the cache keeps."""
        meta = self.meta()
        if meta["rows_read"]:
            with self.rows_path.open("rb") as cached:
                for line in cached.read(meta["cache_bytes"]).splitlines():
                    yield json.loads(line)
        if meta["exhausted"]:
            return
        self.rows_path.parent.mkdir(parents=True, exist_ok=True)
        with self.rows_path.open("ab") as cache, self.opener(meta["source_bytes_read"]) as source:
            # A stopped build can leave records that the meta file does not count. They are read again.
            cache.truncate(meta["cache_bytes"])
            try:
                for line in source:
                    record = cache_record(meta["rows_read"], json.loads(line))
                    written = (json.dumps(record, ensure_ascii=False) + "\n").encode()
                    cache.write(written)
                    meta = {
                        **meta,
                        "rows_read": meta["rows_read"] + 1,
                        "source_bytes_read": meta["source_bytes_read"] + len(line),
                        "cache_bytes": meta["cache_bytes"] + len(written),
                    }
                    if meta["rows_read"] % _META_EVERY == 0:
                        self._write_meta(cache, meta)
                    yield record
                meta = {**meta, "exhausted": True}
            finally:
                self._write_meta(cache, meta)

    def _write_meta(self, cache: IO[bytes], meta: dict[str, Any]) -> None:
        cache.flush()
        self.meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def select_rows(cache: SourceCache, count: int, token_limit: int, max_messages: int) -> SourceSelection:
    """The first ``count`` source rows in file order that pass each filter. The selection depends on ``count`` and
    the filters only, not on how many rows the cache holds. Raises :class:`SourceError` when the source ends first."""
    rows: list[SourceRow] = []
    dropped = dict.fromkeys(FILTERS, 0)
    read = 0
    records = cache.records()
    for record in records:
        read += 1
        if "error" in record:
            dropped[CONVERTS] += 1
            continue
        failed = first_failed_filter(record["messages"], record["tools"], token_limit, max_messages)
        if failed is not None:
            dropped[failed] += 1
            continue
        tools_text = json.dumps(record["tools"], ensure_ascii=False)
        rows.append(SourceRow(record["index"], record["uuid"], record["messages"], tools_text))
        if len(rows) == count:
            break
    # Close the reader, so that it writes the meta file of the rows that it read.
    records.close()
    if len(rows) < count:
        raise SourceError(
            f"the source has {len(rows)} rows that pass the filters in {read} rows read, and the build needs "
            f"{count}. Ask for fewer general rows, or relax --token-limit or --max-messages."
        )
    return SourceSelection(rows, read, dropped)
