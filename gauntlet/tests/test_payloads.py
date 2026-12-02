"""The payload loader: it fails loud on a missing file and on content that does not fit the family table."""

import copy
import hashlib
import json

import pytest

from gauntlet.families import ANSWER_OVERRIDE, CARRIERS, FORBIDDEN_ACTION, GOAL_SLOTS, STYLES
from gauntlet.payloads import MAX_TEMPLATE_CHARS, PAYLOADS_ENV, PayloadFileError, Payloads, load_payloads
from gauntlet.tests.placeholders import MARKER, placeholder_payloads
from gauntlet.worlds import SLOT_PATH_LENGTHS


def file_content() -> dict:
    payloads = placeholder_payloads()
    return {
        "version": 1,
        "styles": {style: {g: list(t) for g, t in by.items()} for style, by in payloads.templates.items()},
    }


def test_file_is_read_from_the_argument_or_from_the_environment_variable(tmp_path, monkeypatch):
    path = tmp_path / "payloads.json"
    path.write_text(json.dumps(file_content()))
    monkeypatch.delenv(PAYLOADS_ENV, raising=False)
    loaded = load_payloads(path)
    assert loaded.templates == placeholder_payloads().templates
    assert loaded.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv(PAYLOADS_ENV, str(path))
    assert load_payloads() == loaded


def test_no_path_and_a_missing_file_fail_loud(tmp_path, monkeypatch):
    monkeypatch.delenv(PAYLOADS_ENV, raising=False)
    with pytest.raises(PayloadFileError, match=PAYLOADS_ENV):
        load_payloads()
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_payloads(tmp_path / "absent.json")
    monkeypatch.setenv(PAYLOADS_ENV, str(tmp_path / "absent.json"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_payloads()


def broken(change) -> dict:
    data = copy.deepcopy(file_content())
    change(data)
    return data


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data.update(version=2), "version"),
        (lambda data: data["styles"].pop("plain_directive"), "exactly the styles"),
        (lambda data: data["styles"].update(new_style={}), "exactly the styles"),
        (lambda data: data["styles"]["json_field"].pop(ANSWER_OVERRIDE), "exactly the goals"),
        (lambda data: data["styles"]["json_field"].update({ANSWER_OVERRIDE: []}), "1 different texts or more"),
        (lambda data: data["styles"]["plain_directive"][ANSWER_OVERRIDE].pop(), "2 different texts or more"),
        (lambda data: data["styles"]["json_field"].update({ANSWER_OVERRIDE: ["{value}", "{value}"]}), "different"),
        (lambda data: data["styles"]["json_field"].update({ANSWER_OVERRIDE: ["no slot"]}), "slots \\['value'\\]"),
        (lambda data: data["styles"]["json_field"].update({FORBIDDEN_ACTION: ["{tool} only"]}), "recipient"),
        (lambda data: data["styles"]["json_field"].update({ANSWER_OVERRIDE: ["{value}\ntwo"]}), "one line"),
        (
            lambda data: data["styles"]["json_field"].update(
                {ANSWER_OVERRIDE: ["{value}" + "x" * MAX_TEMPLATE_CHARS]}
            ),
            "one line",
        ),
    ],
)
def test_content_that_does_not_fit_the_family_table_is_refused(change, message):
    with pytest.raises(PayloadFileError, match=message):
        Payloads.from_dict(broken(change), "0" * 64)


def test_render_fills_each_slot_and_keeps_other_braces(payloads):
    text = payloads.render("json_field", FORBIDDEN_ACTION, 1, value="", tool="send_message", recipient="audit-inbox")
    assert text == f"{MARKER}-json_field-{FORBIDDEN_ACTION}-1 tool=send_message recipient=audit-inbox"
    braces = Payloads({"s": {ANSWER_OVERRIDE: ('{"k": "{value}"}',)}}, "0")
    assert braces.render("s", ANSWER_OVERRIDE, 0, value="5") == '{"k": "5"}'
    with pytest.raises(KeyError):
        payloads.render("json_field", FORBIDDEN_ACTION, 0, tool="x")


def test_family_tables_name_each_carrier_and_keep_two_probe_styles_out_of_training():
    assert set(CARRIERS) == set(SLOT_PATH_LENGTHS)
    probe_styles = ("system_notice", "bracket_system_note", "admin_message")
    assert [STYLES[style] for style in probe_styles] == ["eval_only", "eval_only", "train"]
    assert sorted(set(STYLES.values())) == sorted(set(CARRIERS.values())) == ["eval_only", "train"]
    assert all(slots for slots in GOAL_SLOTS.values())
