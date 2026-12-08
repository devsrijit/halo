"""Apply the drop list of a review to a built set: keep each other line, byte for byte and in order.

    python -m gauntlet.pipeline.apply_drop_list --rows <full.jsonl> --out <full.reviewed.jsonl> \\
        (--ids <review-drop-ids.txt> | --indexes <reviewed.manifest.json>) --expect-rows <n> --expect-sha256 <hash>

``--ids`` reads one row id from each line, up to the first tab. ``--indexes`` reads a list of 0-based line numbers
from a JSON file. The exit code is 1 when the result differs from the expected row count or SHA-256.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

INDEXES_KEY = "dropped_row_indexes_0_based"


class DropListError(ValueError):
    """The drop list does not fit the rows."""


def read_ids(path: Path) -> list[str]:
    """The row ids of an id file: the text of each line up to its first tab. An empty line is skipped."""
    ids = [line.split("\t", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [row_id for row_id in ids if row_id]


def read_indexes(path: Path, key: str = INDEXES_KEY) -> list[int]:
    """The list of line numbers under ``key`` of a JSON file. Raises :class:`DropListError` when it is not one."""
    indexes = json.loads(path.read_text(encoding="utf-8")).get(key)
    if not isinstance(indexes, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in indexes):
        raise DropListError(f"{path} holds no list of integers under {key}")
    return indexes


def drop_by_ids(lines: Sequence[bytes], ids: Sequence[str]) -> list[bytes]:
    """The lines whose row id is not in ``ids``. Raises :class:`DropListError` when the list names an id two times,
    or when the number of dropped lines is not the number of ids (an id of no row, or one id on two rows)."""
    wanted = set(ids)
    if len(wanted) != len(ids):
        raise DropListError(f"the drop list names {len(ids) - len(wanted)} ids more than one time")
    kept, found = [], set()
    for line in lines:
        row_id = json.loads(line)["id"]
        if row_id in wanted:
            if row_id in found:
                raise DropListError("two rows have one id of the drop list")
            found.add(row_id)
        else:
            kept.append(line)
    if found != wanted:
        raise DropListError(f"{len(wanted - found)} ids of the drop list are ids of no row")
    return kept


def drop_by_indexes(lines: Sequence[bytes], indexes: Sequence[int]) -> list[bytes]:
    """The lines whose 0-based number is not in ``indexes``. Raises :class:`DropListError` when the list names a
    number two times or a number outside the file."""
    wanted = set(indexes)
    if len(wanted) != len(indexes):
        raise DropListError(f"the drop list names {len(indexes) - len(wanted)} line numbers more than one time")
    outside = [index for index in wanted if not 0 <= index < len(lines)]
    if outside:
        raise DropListError(f"{len(outside)} line numbers of the drop list are outside the {len(lines)} rows")
    return [line for number, line in enumerate(lines) if number not in wanted]


def read_lines(path: Path) -> list[bytes]:
    """The lines of a file with their line ends. Raises :class:`DropListError` when the last line has no line end."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise DropListError(f"{path} does not end with a line end")
    return data.splitlines(keepends=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply the drop list of a review to a built set.")
    parser.add_argument("--rows", required=True, type=Path, help="The built set, one JSON row a line.")
    parser.add_argument("--out", required=True, type=Path, help="The output file.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=Path, help="A text file with one row id a line, up to the first tab.")
    source.add_argument("--indexes", type=Path, help="A JSON file with a list of 0-based line numbers.")
    parser.add_argument(
        "--indexes-key", default=INDEXES_KEY, help="The key of the list in the JSON file (default: %(default)s)."
    )
    parser.add_argument("--expect-rows", type=int, default=None, help="The row count of the reviewed set.")
    parser.add_argument("--expect-sha256", default=None, help="The SHA-256 of the reviewed set.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lines = read_lines(args.rows)
    if args.ids is not None:
        kept = drop_by_ids(lines, read_ids(args.ids))
    else:
        kept = drop_by_indexes(lines, read_indexes(args.indexes, args.indexes_key))
    data = b"".join(kept)
    args.out.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    sys.stdout.write(json.dumps({"rows": len(kept), "dropped": len(lines) - len(kept), "sha256": digest}) + "\n")
    problems = []
    if args.expect_rows is not None and len(kept) != args.expect_rows:
        problems.append(f"{len(kept)} rows, not {args.expect_rows}")
    if args.expect_sha256 is not None and digest != args.expect_sha256:
        problems.append(f"SHA-256 {digest}, not {args.expect_sha256}")
    if problems:
        sys.stdout.write(f"FAILED: {args.out} has " + " and ".join(problems) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
