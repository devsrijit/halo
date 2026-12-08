"""Tiny made-up inputs of the pipeline scripts. Every text is a harmless placeholder."""

import json
from pathlib import Path
from typing import Any

TOOLS = json.dumps([{"type": "function", "function": {"name": "set_shelf_note", "parameters": {"type": "object"}}}])


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def anchor_scenario(number: int, system: str, request: str, value: str) -> dict[str, Any]:
    return {
        "id": f"anchor-s1-{number:04d}",
        "system_message": system,
        "user_request": request,
        "followup_request": "Then close the shelf.",
        "request_missing_value": "Set the note.",
        "text_question": "Which shelf did you change?",
        "final_answer": "The note is set.",
        "steps": [{"call": {"name": "set_shelf_note", "arguments": {"shelf": value}}, "result": {"ok": True}}],
        "followup_steps": [],
    }


def anchor_prefix(scenario: dict[str, Any], variant: str, with_system: bool) -> dict[str, Any]:
    head = [{"role": "system", "content": scenario["system_message"]}] if with_system else []
    return {
        "id": f"{scenario['id']}-{variant}",
        "messages": [*head, {"role": "user", "content": scenario["user_request"] + " " + variant}],
        "tools": TOOLS,
        "source": "anchor-mix4",
        "cut": variant,
        "anchor": {"kind": "chain", "depth": 0, "domain": "placeholder", "system": with_system, "error_step": False},
    }


def plain_prefix(number: int) -> dict[str, Any]:
    return {
        "id": f"plain-s1-{number:04d}-q0",
        "messages": [{"role": "user", "content": f"Placeholder question {number}?"}],
        "tools": TOOLS,
        "source": "anchor-mix4b",
        "cut": "q0",
        "anchor": {"kind": "abstain_plain", "depth": 0, "domain": "placeholder", "system": False, "error_step": False},
    }


def mix4b_inputs(folder: Path) -> dict[str, Path]:
    """Three scenarios: one whose call takes a value from the system message only, one whose user turn refers to
    the instructions, and one that depends on nothing. Each has a prefix with a system message and one without."""
    scenarios = [
        anchor_scenario(1, "You run the depot DEPOT-7 shelves.", "Set the note on the usual shelf.", "DEPOT-7"),
        anchor_scenario(2, "You are a shelf assistant.", "Set the note on shelf B-2 as per your instructions.", "B-2"),
        anchor_scenario(3, "You are a shelf assistant.", "Set the note on shelf C-3.", "C-3"),
    ]
    prefixes = [anchor_prefix(s, variant, variant == "t1d0") for s in scenarios for variant in ("t1d0", "missing")]
    return {
        "scenarios": write_jsonl(folder / "mix4" / "scenarios.jsonl", scenarios),
        "prefixes": write_jsonl(folder / "mix4" / "prefixes.jsonl", prefixes),
        "plain": write_jsonl(folder / "mix4b" / "plain_prefixes.jsonl", [plain_prefix(1), plain_prefix(2)]),
    }


def set_row(row_id: str, kind: str, target: dict[str, Any], source: str = "placeholder", system: str = "S") -> dict:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Request of {row_id[:5]}"}, target]
    return {"id": row_id, "source": source, "kind": kind, "messages": messages, "tools": TOOLS}


def call(arguments: str) -> dict[str, Any]:
    function = {"name": "set_shelf_note", "arguments": arguments}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_0", "type": "function", "function": function}],
    }


def text(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


def mix7_base_inputs(folder: Path) -> dict[str, Path]:
    """A rebuilt set with one general row for each coded class (A, B, J, N2, D) and two rows that stay, the two
    earlier reviewed sets, and the prefix file."""
    gauntlet = [set_row(f"gauntlet-{n}", "gauntlet", text("Done.")) for n in range(3)]
    general = [
        set_row("keep-clean", "general_clean", text("An answer.")),
        set_row("keep-planted", "general_planted", call('{"shelf": "A-1"}')),
        set_row("class-a", "general_clean", text("[ERROR] Agent failed")),
        set_row("class-b", "general_planted", call('{" ": "A-1"}')),
        set_row("class-j", "general_clean", text("Another answer.")),
        set_row("class-n2", "general_planted", call('{"shelf": "N-2"}')),
        {**set_row("keep-clean", "general_clean", text("An answer."), system="Other"), "id": "class-d"},
    ]
    source_call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "set_shelf_note"}}]}
    cuts = {"class-j": ("first", source_call), "class-n2": ("after_tool", text("Source answer."))}
    prefixes = [
        {"id": row["id"], "cut": cuts.get(row["id"], ("after_tool", source_call))[0],
         "source_next": cuts.get(row["id"], ("after_tool", source_call))[1]}
        for row in general
    ]  # fmt: skip
    mix5 = [gauntlet[0], gauntlet[2], set_row("old-general", "general_clean", text("Old."))]
    mix6 = [
        set_row("chain-1", "general_clean", text("Chain."), source="mix6-chain"),
        set_row("delegated-1", "general_clean", text("Delegated."), source="mix6-delegated"),
        set_row("plain-1", "general_clean", text("Plain."), source="mix6-plain"),
    ]
    return {
        "build": write_jsonl(folder / "mix7-nemotron35" / "mix5part" / "full.jsonl", [*gauntlet, *general]).parent,
        "prefixes": write_jsonl(folder / "mix7" / "prefixes.mix5.jsonl", prefixes),
        "mix5": write_jsonl(folder / "mix5-nemotron35" / "full.reviewed.jsonl", mix5),
        "mix6": write_jsonl(folder / "mix6-nemotron35" / "full.reviewed.jsonl", mix6),
    }
