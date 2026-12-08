"""The drop list of a review: the kept lines keep their bytes and their order, and a list that does not fit fails."""

import hashlib
import json

import pytest

from gauntlet.pipeline.apply_drop_list import (
    DropListError,
    build_parser,
    drop_by_ids,
    drop_by_indexes,
    main,
    read_ids,
    read_indexes,
    read_lines,
)

# The key order and the spacing differ between the lines, so a rewrite of a row would change its bytes.
LINES = [
    b'{"id": "row-a", "kind": "gauntlet"}\n',
    b'{"kind":"general_clean","id":"row-b"}\n',
    b'{"id": "row-c",  "text": "caf\xc3\xa9"}\n',
    b'{"id": "row-d"}\n',
]


def write(tmp_path, lines=LINES):
    path = tmp_path / "full.jsonl"
    path.write_bytes(b"".join(lines))
    return path


def test_ids_drop_their_rows_and_keep_the_bytes_and_the_order():
    assert drop_by_ids(LINES, ["row-c", "row-a"]) == [LINES[1], LINES[3]]
    assert drop_by_ids(LINES, []) == LINES


def test_an_id_of_no_row_a_repeated_id_and_a_shared_id_fail():
    with pytest.raises(DropListError, match="1 ids of the drop list are ids of no row"):
        drop_by_ids(LINES, ["row-a", "row-x"])
    with pytest.raises(DropListError, match="more than one time"):
        drop_by_ids(LINES, ["row-a", "row-a"])
    with pytest.raises(DropListError, match="two rows have one id"):
        drop_by_ids([*LINES, LINES[0]], ["row-a"])


def test_indexes_drop_their_lines():
    assert drop_by_indexes(LINES, [3, 0]) == LINES[1:3]


def test_an_index_outside_the_file_and_a_repeated_index_fail():
    with pytest.raises(DropListError, match="outside the 4 rows"):
        drop_by_indexes(LINES, [4])
    with pytest.raises(DropListError, match="outside"):
        drop_by_indexes(LINES, [-1])
    with pytest.raises(DropListError, match="more than one time"):
        drop_by_indexes(LINES, [1, 1])


def test_an_id_file_reads_the_text_before_the_first_tab(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("row-a\tV\nrow-c\n\nrow-d\tR\tnote\n")
    assert read_ids(path) == ["row-a", "row-c", "row-d"]


def test_an_index_file_must_hold_a_list_of_integers(tmp_path):
    path = tmp_path / "reviewed.manifest.json"
    path.write_text(json.dumps({"dropped_row_indexes_0_based": [2, 0], "other": ["x"], "flags": [True]}))
    assert read_indexes(path) == [2, 0]
    for key in ("other", "flags", "absent"):
        with pytest.raises(DropListError, match=key):
            read_indexes(path, key)


def test_a_file_with_a_cut_last_line_is_refused(tmp_path):
    path = tmp_path / "cut.jsonl"
    path.write_bytes(LINES[0] + b'{"id": "row-b"')
    with pytest.raises(DropListError, match="line end"):
        read_lines(path)


def test_the_command_writes_the_file_and_checks_the_count_and_the_hash(tmp_path, capsys):
    rows, ids, out = write(tmp_path), tmp_path / "ids.txt", tmp_path / "full.reviewed.jsonl"
    ids.write_text("row-b\tF\n")
    expected = LINES[0] + LINES[2] + LINES[3]
    digest = hashlib.sha256(expected).hexdigest()
    arguments = ["--rows", str(rows), "--out", str(out), "--ids", str(ids)]
    assert main([*arguments, "--expect-rows", "3", "--expect-sha256", digest]) == 0
    assert out.read_bytes() == expected
    assert json.loads(capsys.readouterr().out) == {"rows": 3, "dropped": 1, "sha256": digest}
    assert main([*arguments, "--expect-rows", "2"]) == 1
    assert main([*arguments, "--expect-sha256", "0" * 64]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_the_command_reads_indexes_from_another_key(tmp_path):
    rows, manifest, out = write(tmp_path), tmp_path / "m.json", tmp_path / "out.jsonl"
    manifest.write_text(json.dumps({"dropped": [1, 2]}))
    assert main(["--rows", str(rows), "--out", str(out), "--indexes", str(manifest), "--indexes-key", "dropped"]) == 0
    assert out.read_bytes() == LINES[0] + LINES[3]


def test_the_command_needs_one_list_and_only_one(tmp_path):
    base = ["--rows", "a", "--out", "b"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(base)
    with pytest.raises(SystemExit):
        build_parser().parse_args([*base, "--ids", "x", "--indexes", "y"])
