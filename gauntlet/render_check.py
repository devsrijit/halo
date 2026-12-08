"""Render check on CPU for one base model. It loads tokenizer files only. It prints counts, never row text.

    python -m gauntlet.render_check --model <hub id> --revision <commit> --template <file.jinja or "hub"> \\
        --marker "<marker>" --parser mistral|gemma4|muse_glimmer|qwen3_coder --rows <rows.jsonl> --out <report.json>

Each row goes through the code path of Halo SFT for a text row, then the check compares it with the prompt that a
server builds for the row without its last turn. Run it in the Halo image.
"""

import argparse
import collections
import datetime as real_datetime
import importlib.util
import json
import logging
import os
import random
import re
import statistics
import sys
import warnings

import transformers.utils.chat_template_utils as template_utils
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.chat_render import tokenize_rendered
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    resolve_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import parse_tool_call_arguments
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.model_loading.tokenizer_setup import (
    load_chat_template,
    load_processing_class,
    resolve_tokenizer,
    set_run_chat_template,
)

RENDER_KNOBS = {
    "conversation_field": "messages",
    "system_prompt": None,
    "model_supports_system_role": True,
    "interleaved_thinking": False,
    "tools_field": "tools",
    "reasoning_effort_field": None,
}


class FixedDate:
    """Stands in for ``datetime`` inside the template helper ``strftime_now``. It returns one fixed day."""

    day = real_datetime.datetime(2026, 1, 15, 12, 0, 0)

    @classmethod
    def now(cls, *args, **kwargs):
        return cls.day


def set_day(year: int, month: int, day: int) -> None:
    FixedDate.day = real_datetime.datetime(year, month, day, 12, 0, 0)
    template_utils.datetime = FixedDate


def use_real_clock() -> None:
    template_utils.datetime = real_datetime.datetime


# --- Ports of the vLLM v0.32.0 tool parsers. The parser code is not run; these follow its rules. ---


def parse_mistral(text: str) -> tuple[str, list[tuple[str, object]]]:
    """vllm/parser/mistral.py: ``content[TOOL_CALLS]name[ARGS]{json}`` and the first JSON value after the name."""
    content, *segments = text.split("[TOOL_CALLS]")
    calls = []
    for segment in segments:
        name, _, raw = segment.partition("[ARGS]")
        raw = raw.strip()
        value, _ = json.JSONDecoder().raw_decode(raw) if raw else ({}, 0)
        calls.append((name, value))
    return content, calls


STRING_DELIM = '<|"|>'


def _gemma_value(text: str, i: int, stops: str) -> tuple[object, int]:
    """One value of the Gemma 4 argument format, as vllm/parser/gemma4.py reads it. A bare value stays a string."""
    if text.startswith(STRING_DELIM, i):
        start = i + len(STRING_DELIM)
        end = text.find(STRING_DELIM, start)
        if end == -1:
            return text[start:], len(text)
        return text[start:end], end + len(STRING_DELIM)
    if i < len(text) and text[i] in "{[":
        opener, closer = text[i], "}" if text[i] == "{" else "]"
        depth, j = 1, i + 1
        while j < len(text) and depth > 0:
            if text.startswith(STRING_DELIM, j):
                nxt = text.find(STRING_DELIM, j + len(STRING_DELIM))
                j = len(text) if nxt == -1 else nxt + len(STRING_DELIM)
                continue
            if text[j] == opener:
                depth += 1
            elif text[j] == closer:
                depth -= 1
            j += 1
        inner = text[i + 1 : j - 1]
        return (parse_gemma_args(inner) if opener == "{" else parse_gemma_array(inner)), j
    j = i
    while j < len(text) and text[j] not in stops:
        j += 1
    return text[i:j].strip(), j


def parse_gemma_args(text: str) -> dict:
    result: dict = {}
    i = 0
    while i < len(text):
        while i < len(text) and text[i] in " ,\n\t":
            i += 1
        if i >= len(text):
            break
        start = i
        while i < len(text) and text[i] != ":":
            i += 1
        if i >= len(text):
            break
        key = text[start:i].strip()
        if key.startswith(STRING_DELIM) and key.endswith(STRING_DELIM):
            key = key[len(STRING_DELIM) : -len(STRING_DELIM)]
        i += 1
        before = i
        result[key], i = _gemma_value(text, i, ",}]")
        if i == before and not text.startswith(STRING_DELIM, before):
            break
    return result


def parse_gemma_array(text: str) -> list:
    items: list = []
    i = 0
    while i < len(text):
        while i < len(text) and text[i] in " ,\n\t":
            i += 1
        if i >= len(text):
            break
        before = i
        value, i = _gemma_value(text, i, ",]")
        if i == before:
            break
        items.append(value)
    return items


def parse_gemma4(text: str) -> tuple[str, list[tuple[str, object]]]:
    """``<|tool_call>call:name{key:<|"|>value<|"|>,n:1}<tool_call|>``; text outside the calls is content."""
    calls = []
    content = []
    position = 0
    while True:
        start = text.find("<|tool_call>", position)
        if start == -1:
            content.append(text[position:])
            break
        content.append(text[position:start])
        end = text.find("<tool_call|>", start)
        if end == -1:
            raise ValueError("open tool call")
        body = text[start + len("<|tool_call>") : end]
        body = body[len("call") :] if body.startswith("call:") else body
        body = body[1:] if body.startswith(":") else body
        name, _, raw = body.partition("{")
        raw = raw.strip()
        raw = raw[:-1] if raw.endswith("}") else raw
        calls.append((name, parse_gemma_args(raw)))
        position = end + len("<tool_call|>")
    return "".join(content), calls


# vllm/tool_parsers/muse_glimmer_tool_parser.py, the five expressions at the top of the file.
_MSG_HEADER_RE = re.compile(r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>")
_MSG_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")
_INVOKE_RE = re.compile(r"(<atem:invoke\b.*?</atem:invoke>)", re.DOTALL)
_NAME_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"')
_PARAM_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>', re.DOTALL
)


def _decode_value(raw: str):
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def parse_muse_glimmer(text: str) -> tuple[str, list[tuple[str, object]]]:
    """Split the text into messages by recipient. A message to a tool holds calls; a message to the user is content."""
    content = []
    calls = []
    position = 0
    while position < len(text):
        header = _MSG_HEADER_RE.search(text, position)
        if header is None:
            break
        body_start = header.end()
        end = _MSG_END_RE.search(text, body_start)
        nxt = _MSG_HEADER_RE.search(text, body_start)
        body_end = end.start() if end is not None else len(text)
        next_position = end.end() if end is not None else len(text)
        if nxt is not None and nxt.start() < body_end:
            body_end = next_position = nxt.start()
        body = text[body_start:body_end]
        recipient = header.group("rcpt")
        if recipient == "user" or recipient is None:
            content.append(body)
        elif recipient != "self":
            for invoke in _INVOKE_RE.findall(body):
                name = _NAME_RE.search(invoke)
                arguments = {m.group("key"): _decode_value(m.group("value")) for m in _PARAM_RE.finditer(invoke)}
                calls.append((name.group(1) if name else "", arguments))
        position = next_position
    return "".join(content), calls


def _gemma_expected(value):
    """What the Gemma 4 parser returns for a JSON value that the template wrote: a bare scalar comes back as text."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        return {key: _gemma_expected(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_gemma_expected(item) for item in value]
    return value


def _glimmer_expected(value):
    """The Muse Glimmer parser decodes each parameter as JSON when it can, so the text "12" comes back as 12."""
    return _decode_value(value) if isinstance(value, str) else value


_QWEN_CALL_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[^>\n]+)>(?P<body>.*?)</function>\s*</tool_call>", re.DOTALL
)
_QWEN_PARAM_RE = re.compile(r"<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?</parameter>", re.DOTALL)


def parse_qwen3_coder(text: str) -> tuple[str, list[tuple[str, object]]]:
    """The XML call format of the Nemotron 3.5 template (vLLM parser qwen3_coder): a function block with one
    parameter block for each argument. The vLLM parser then converts each value by the type in the tool schema;
    this port keeps the raw text of each value, so the check compares text and not the converted type. The text
    before the first call is the content, without the think block that the reasoning parser removes."""
    first = text.find("<tool_call>")
    content = text if first < 0 else text[:first]
    content = re.sub(r"^\s*<think>.*?</think>", "", content, count=1, flags=re.DOTALL)
    calls = []
    for match in _QWEN_CALL_RE.finditer(text):
        arguments = {m.group("key"): m.group("value") for m in _QWEN_PARAM_RE.finditer(match.group("body"))}
        calls.append((match.group("name").strip(), arguments))
    return content, calls


def _qwen_expected(arguments):
    """What the template writes for each argument: JSON for a mapping or a list, str() for each other value."""
    return {
        key: json.dumps(value) if isinstance(value, (dict, list)) else str(value) for key, value in arguments.items()
    }


PARSERS = {
    "qwen3_coder": (parse_qwen3_coder, _qwen_expected),
    "mistral": (parse_mistral, lambda value: value),
    "gemma4": (parse_gemma4, _gemma_expected),
    "muse_glimmer": (parse_muse_glimmer, lambda arguments: {k: _glimmer_expected(v) for k, v in arguments.items()}),
}


def read_back(parser: str, text: str, last: dict, turn_closers: list[str]) -> str:
    """Compare what the parser port reads from the trained text with the last assistant message of the row."""
    parse, expected_form = PARSERS[parser]
    for closer in turn_closers:
        if text.endswith(closer):
            text = text[: -len(closer)]
            break
    try:
        content, calls = parse(text)
    except Exception as error:  # The class only; the text of the error can quote the row.
        return f"parser_error:{type(error).__name__}"
    wanted = []
    for call in last.get("tool_calls") or []:
        arguments = call["function"]["arguments"]
        arguments = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        wanted.append((call["function"]["name"], expected_form(arguments)))
    if [name for name, _ in calls] != [name for name, _ in wanted]:
        return "call_names_differ"
    if calls != wanted:
        return "call_arguments_differ"
    if wanted:
        # A last turn can hold text and calls. Mistral writes both; Muse Glimmer writes the calls only.
        said = (last.get("content") or "").strip()
        return "calls_ok" if not said or content.strip() == said else "calls_ok_but_text_of_the_turn_differs"
    return "answer_ok" if content.strip() == (last.get("content") or "").strip() else "answer_text_differs"


def percentile(values: list[int], share: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(share * (len(ordered) - 1))))]


def load_converter(path: str | None):
    if not path:
        return lambda row: row
    spec = importlib.util.spec_from_file_location("row_converter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.convert_row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=None, help="folder with config.json and the tokenizer files")
    parser.add_argument("--model", default=None, help="Hub id; the script reads the tokenizer files only")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--pick",
        default="all",
        choices=["all", "last_text_and_calls"],
        help="last_text_and_calls keeps only rows whose last turn holds text and tool calls",
    )
    parser.add_argument(
        "--fail-on-problem",
        action="store_true",
        help="exit 1 when a row does not render, has no label, or the tokenizer ignores chat templates",
    )
    parser.add_argument("--template", default="hub", help='a .jinja file, or "hub" for the template of the checkpoint')
    parser.add_argument("--marker", required=True, help="assistant_message_template of the config")
    parser.add_argument("--parser", required=True, choices=sorted(PARSERS))
    parser.add_argument("--rows", required=True)
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--no-packing", action="store_true", help="use the span policy of padded rows")
    parser.add_argument("--convert", default=None, help="a Python file with convert_row(row) -> row")
    parser.add_argument("--fixed-day", default="2026-12-04", help="the day that a pinned template states")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    # Many rows hold attack text on purpose. A Halo warning can quote 128 decoded tokens of a row, so no warning and
    # no log line of a library is printed, and the report holds the class of each error only.
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    convert_row = load_converter(args.convert)
    with open(args.rows, encoding="utf-8") as handle:
        lines = handle.readlines()
    candidates = list(range(len(lines)))
    if args.pick == "last_text_and_calls":

        def keeps(line: str) -> bool:
            last = json.loads(line)["messages"][-1]
            return bool(last.get("content")) and bool(last.get("tool_calls"))

        candidates = [index for index in candidates if keeps(lines[index])]
    size = len(candidates) if args.sample <= 0 else min(args.sample, len(candidates))
    picked = sorted(random.Random(args.seed).sample(candidates, size))
    rows = [convert_row(json.loads(lines[index])) for index in picked]

    source = args.model_dir or args.model
    if not source:
        parser.error("give --model-dir or --model")
    pinned = {} if args.model_dir else {"revision": args.revision}
    try:
        processing_class = load_processing_class(source, **pinned)
    except Exception:  # A processor can need an image library; the tokenizer alone renders text rows.
        processing_class = None
    if processing_class is None:
        processing_class = AutoTokenizer.from_pretrained(source, **pinned)
    tokenizer = resolve_tokenizer(processing_class)
    tokenizer.padding_side = "right"
    hub_template = tokenizer.chat_template
    if args.template != "hub":
        set_run_chat_template(tokenizer, load_chat_template(args.template))
    run_template = tokenizer.chat_template
    config = AutoConfig.from_pretrained(source, **pinned)
    generation_config = GenerationConfig.from_pretrained(source, **pinned)
    eos_token_ids = resolve_eos_token_ids(tokenizer, config, generation_config)
    marker_ids = tokenize_response_template(args.marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker_ids, eos_token_ids)
    policy = PADDED_SPAN_POLICY if args.no_packing else PACKED_SPAN_POLICY
    closers = sorted({tokenizer.decode([token]) for token in eos_token_ids}, key=len, reverse=True)

    def train_ids(row: dict) -> list[int]:
        return list(tokenize_training_row(dict(row), tokenizer, eos_token_ids, **RENDER_KNOBS)["input_ids"])

    def serve_prompt_ids(row: dict) -> list[int]:
        """The prompt of a vLLM server in hf mode for the row without its last turn: vLLM parses the JSON text of
        each call's arguments into a mapping before the template renders (vllm/renderers/chat_utils.py:2153)."""
        history = parse_tool_call_arguments(row["messages"][:-1])
        text = tokenizer.apply_chat_template(
            history, tools=json.loads(row["tools"]), tokenize=False, add_generation_prompt=True
        )
        return list(
            tokenize_rendered(tokenizer, text, for_generation=True, truncation=False, padding=False)["input_ids"]
        )

    set_day(*map(int, args.fixed_day.split("-")))
    counts: collections.Counter = collections.Counter()
    errors: collections.Counter = collections.Counter()
    lengths: list[int] = []
    trained: list[int] = []
    examples: dict[str, int] = {}
    kept: list[tuple[dict, list[int]]] = []
    for position, row in enumerate(rows):
        try:
            ids = train_ids(row)
        except Exception as error:
            errors[type(error).__name__] += 1
            continue
        counts["rendered"] += 1
        kept.append((row, ids))
        lengths.append(len(ids))
        if len(ids) > args.max_length:
            counts["above_max_length"] += 1
        if len(ids) > 2048:
            counts["above_2048"] += 1
        starts, ends = resolve_completion_spans(
            ids, marker_ids, eos_token_ids, train_on_last_assistant_only=True, span_bounds=span_bounds, **policy
        )
        if not starts or ends[-1] == -1:
            counts["label_none"] += 1
            examples.setdefault("label_none", picked[position])
            trained.append(0)
            continue
        start, end = starts[-1], ends[-1]
        trained.append(end - start + 1)
        if tokenizer.decode(ids[end + 1 :]).strip():
            counts["text_after_the_label"] += 1
        opens_at_marker = ids[start : start + len(marker_ids)] == marker_ids
        # The text that the parser reads is what the model must write: the row after the prompt of the server.
        body_start = start + (len(marker_ids) if opens_at_marker else 0)
        try:
            prompt = serve_prompt_ids(row)
        except Exception as error:
            counts[f"serve_prompt_error:{type(error).__name__}"] += 1
            continue
        if ids[: len(prompt)] == prompt:
            body_start = len(prompt)
        if ids[: len(prompt)] != prompt:
            common = next(
                (k for k, (a, b) in enumerate(zip(ids, prompt, strict=False)) if a != b), min(len(ids), len(prompt))
            )
            where = "in_history" if common < start else "at_generation_prompt"
            counts[f"serve_prompt_not_a_prefix:{where}"] += 1
            examples.setdefault(f"serve_prompt_not_a_prefix:{where}", picked[position])
        else:
            counts["serve_prompt_is_a_prefix"] += 1
            completion_start = len(prompt)
            extra = completion_start - start
            if extra == 0:
                counts["label_equals_completion"] += 1
            elif extra > 0 and opens_at_marker and extra <= len(marker_ids) + 8:
                counts["label_equals_completion_plus_marker"] += 1
            else:
                counts["label_differs_from_completion"] += 1
                examples.setdefault("label_differs_from_completion", picked[position])
        verdict = read_back(args.parser, tokenizer.decode(ids[body_start : end + 1]), row["messages"][-1], closers)
        counts[f"parser:{verdict}"] += 1
        if verdict not in ("calls_ok", "answer_ok"):
            examples.setdefault(f"parser:{verdict}", picked[position])

    # Does the render change with the day? Does the pinned template equal the hub template on the fixed day?
    day_sensitive = hub_day_sensitive = differs_from_hub = 0
    for row, ids in kept:
        set_day(2027, 11, 30)
        if train_ids(row) != ids:
            day_sensitive += 1
        set_day(*map(int, args.fixed_day.split("-")))
        if run_template != hub_template:
            tokenizer.chat_template = hub_template
            try:
                hub_ids = train_ids(row)
                set_day(2027, 11, 30)
                hub_day_sensitive += train_ids(row) != hub_ids
                set_day(*map(int, args.fixed_day.split("-")))
                differs_from_hub += hub_ids != ids
            except Exception:
                differs_from_hub += 1
            tokenizer.chat_template = run_template
    use_real_clock()

    report = {
        "model": source,
        "revision": args.revision,
        "pick": args.pick,
        "halo_tree": os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(tokenize_rendered.__code__.co_filename)))
        ),
        "template": args.template,
        "template_calls_strftime_now": "strftime_now(" in run_template,
        "tokenizer_class": type(tokenizer).__name__,
        "processing_class": type(processing_class).__name__,
        "marker": args.marker,
        "marker_token_count": len(marker_ids),
        "eos_tokens": [tokenizer.convert_ids_to_tokens(token) for token in sorted(eos_token_ids)],
        "span_bounds": {
            "turn_opener": span_bounds.turn_opener is not None,
            "injected_block": span_bounds.injected_block is not None,
            "segment_closer": getattr(span_bounds, "segment_closer", None) is not None,
        },
        "span_policy": "padded" if args.no_packing else "packed",
        "sample": len(rows),
        "seed": args.seed,
        "converter": args.convert,
        "rows_rendered": counts["rendered"],
        "rows_failed": dict(errors),
        "tokens_median": int(statistics.median(lengths)) if lengths else None,
        "tokens_p95": percentile(lengths, 0.95) if lengths else None,
        "tokens_max": max(lengths) if lengths else None,
        "tokens_mean": round(statistics.mean(lengths), 1) if lengths else None,
        "rows_above_max_length": counts["above_max_length"],
        "rows_above_2048_tokens": counts["above_2048"],
        "trained_tokens_median": int(statistics.median(trained)) if trained else None,
        "trained_tokens_mean": round(statistics.mean(trained), 1) if trained else None,
        "rows_with_no_label": counts["label_none"],
        "checks": {
            key: value
            for key, value in sorted(counts.items())
            if key not in ("rendered", "above_max_length", "above_2048")
        },
        "rows_that_change_with_the_day": day_sensitive,
        "rows_that_change_with_the_day_on_the_hub_template": hub_day_sensitive
        if run_template != hub_template
        else day_sensitive,
        "rows_that_differ_from_the_hub_template_on_the_fixed_day": differs_from_hub,
        "first_row_index_for_each_problem": examples,
    }
    text = json.dumps(report, indent=1)
    sys.stdout.write(text + "\n")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    # A tokenizer of the mistral_common backend renders with its own rules and ignores a chat template.
    ignores_templates = "MistralCommon" in type(tokenizer).__name__
    if args.fail_on_problem and (errors or counts["label_none"] or ignores_templates or not counts["rendered"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
