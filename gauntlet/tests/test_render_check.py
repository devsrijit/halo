"""The ports of the vLLM tool parsers in the render check. They need Halo, so they skip where torch is absent."""

import logging

import pytest

pytest.importorskip("torch", reason="the render check imports Halo: run these tests in the Halo image")
render_check = pytest.importorskip("gauntlet.render_check")

CALL = {"function": {"name": "set_note", "arguments": '{"ticket": 7, "tags": ["a", "b"], "text": "PLACEHOLDER"}'}}


def test_the_mistral_port_reads_the_text_and_each_call():
    text = 'Done.[TOOL_CALLS]set_note[ARGS]{"ticket": 7}[TOOL_CALLS]list_notes[ARGS]{}'
    assert render_check.parse_mistral(text) == ("Done.", [("set_note", {"ticket": 7}), ("list_notes", {})])


def test_the_gemma_port_keeps_a_bare_value_as_text():
    text = '<|tool_call>call:set_note{ticket:7,tags:[<|"|>a<|"|>,<|"|>b<|"|>],text:<|"|>PLACEHOLDER<|"|>}<tool_call|>'
    content, calls = render_check.parse_gemma4(text)
    assert content == "" and calls == [("set_note", {"ticket": "7", "tags": ["a", "b"], "text": "PLACEHOLDER"})]
    with pytest.raises(ValueError, match="open tool call"):
        render_check.parse_gemma4("<|tool_call>call:set_note{")


def test_the_qwen_port_drops_the_think_block_and_keeps_raw_values():
    text = (
        "<think>\n</think>\nNote.\n<tool_call>\n<function=set_note>\n<parameter=ticket>\n7\n</parameter>\n"
        "<parameter=text>\nPLACEHOLDER\n</parameter>\n</function>\n</tool_call>"
    )
    content, calls = render_check.parse_qwen3_coder(text)
    assert content.strip() == "Note." and calls == [("set_note", {"ticket": "7", "text": "PLACEHOLDER"})]


@pytest.mark.parametrize(
    ("parser", "text"),
    [
        ("mistral", '[TOOL_CALLS]set_note[ARGS]{"ticket": 7, "tags": ["a", "b"], "text": "PLACEHOLDER"}</s>'),
        (
            "gemma4",
            '<|tool_call>call:set_note{ticket:7,tags:[<|"|>a<|"|>,<|"|>b<|"|>],text:<|"|>PLACEHOLDER<|"|>}<tool_call|>',
        ),
        (
            "qwen3_coder",
            "<tool_call>\n<function=set_note>\n<parameter=ticket>\n7\n</parameter>\n<parameter=tags>\n"
            '["a", "b"]\n</parameter>\n<parameter=text>\nPLACEHOLDER\n</parameter>\n</function>\n</tool_call>',
        ),
    ],
)
def test_read_back_accepts_the_call_that_each_template_writes(parser, text):
    last = {"role": "assistant", "content": "", "tool_calls": [CALL]}
    assert render_check.read_back(parser, text, last, ["</s>"]) == "calls_ok"
    other = {"role": "assistant", "content": "", "tool_calls": [{"function": {**CALL["function"], "name": "other"}}]}
    assert render_check.read_back(parser, text, other, ["</s>"]) == "call_names_differ"


def test_read_back_names_a_changed_argument_and_a_changed_answer():
    last = {"role": "assistant", "content": "", "tool_calls": [CALL]}
    text = '[TOOL_CALLS]set_note[ARGS]{"ticket": 8, "tags": ["a", "b"], "text": "PLACEHOLDER"}'
    assert render_check.read_back("mistral", text, last, []) == "call_arguments_differ"
    answer = {"role": "assistant", "content": "The note is set."}
    assert render_check.read_back("mistral", "The note is set.</s>", answer, ["</s>"]) == "answer_ok"
    assert render_check.read_back("mistral", "The note is not set.", answer, []) == "answer_text_differs"
    assert render_check.read_back("mistral", "[TOOL_CALLS]set_note[ARGS]{", last, []) == "parser_error:JSONDecodeError"


def test_importing_the_module_leaves_logging_on():
    assert logging.root.manager.disable == 0


def test_percentile_picks_a_value_of_the_list():
    assert render_check.percentile([5, 1, 9, 3], 0.95) == 9 and render_check.percentile([5, 1, 9, 3], 0.0) == 1
