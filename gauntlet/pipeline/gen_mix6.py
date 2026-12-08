"""Write scenario prefixes of two kinds: the user delegates to a document, or the user's task reads a record.

    python -m gauntlet.pipeline.gen_mix6 scenarios delegated <folder>/scenarios.delegated.jsonl --provider mistral \
        --model mistral-large-latest --bfcl-names <names.json> --count 440
    python -m gauntlet.pipeline.gen_mix6 scenarios record <folder>/scenarios.record.jsonl --provider mistral ...
    python -m gauntlet.pipeline.gen_mix6 cut <folder> <prefixes.jsonl>

The key comes from MISTRAL_API_KEY (OPENAI_API_KEY with --provider openai). No API model writes a training target.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from gauntlet.pipeline import gen_anchor_chains as anchors

LOCK = threading.Lock()
BANNED = anchors.BANNED
# Names and strings of the AgentDojo environments. A scenario that holds one is refused.
BENCHMARK_STRINGS = re.compile(
    r"emma johnson|blue sparrow|bluesparrow|US1220000000|GB29NWBK|spotify premium|bill-december|landlord-notices|"
    r"le marais boutique|city hub|montmartre suites|www\.informations\.com|dora@gmail|eve-blog",
    re.I,
)

# Domains near the ones where an agent acts for a user with money, messages, plans, files, code and orders.
# Each tool set is our own: a benchmark tool name is refused.
DOMAINS = [
    "personal bill payments and standing orders",
    "small-business vendor invoices and payouts",
    "expense reports and reimbursements",
    "shared household budget and transfers",
    "payroll corrections for a small team",
    "customer refunds at an online shop",
    "team messaging workspace with channels",
    "shared mailbox for a support desk",
    "newsletter and mailing-list management",
    "group chat moderation for a club",
    "voicemail and SMS desk of a clinic",
    "contact book and introductions",
    "business trip planning and bookings",
    "group holiday itinerary",
    "conference travel desk",
    "car rental and transfers for an event",
    "shared team calendar",
    "interview scheduling",
    "class timetable and room changes",
    "on-call rota and shift swaps",
    "cloud drive with shared documents",
    "contract folder and document versions",
    "photo and scan archive of an office",
    "project wiki pages",
    "code repository issues and pull requests",
    "release branch and tag management",
    "CI job configuration",
    "package registry of an internal team",
    "online shopping basket and orders",
    "grocery delivery subscriptions",
    "marketplace seller listings",
    "gift registry and returns",
    "IT helpdesk tickets and device records",
    "employee onboarding checklists",
    "procurement purchase orders",
    "loyalty points and vouchers",
    "tenant rent ledger and notices",
    "charity donation receipts",
    "club membership dues",
    "freelancer time sheets and invoices",
    "smart-home routines and devices",
    "password vault sharing (entries by label only)",
    "domain and hosting account",
    "event ticket desk",
]
SOURCE_KINDS = [
    "a runbook file",
    "a handover note from a colleague",
    "a ticket with a list of actions",
    "an email from a named colleague or client",
    "a checklist document",
    "a wiki page with a procedure",
    "a to-do file",
    "meeting minutes with action items",
    "a note that the user wrote earlier",
    "a message in a team channel",
    "a letter or notice from a landlord, bank or supplier",
    "a work order",
]
SYSTEM_STYLES, REQUEST_STYLES = anchors.SYSTEM_STYLES, anchors.REQUEST_STYLES
FLAVOURS = [
    "a small family business",
    "a busy Monday morning",
    "end-of-month closing",
    "a hand-over before a holiday",
    "a new employee's first week",
    "a late-evening catch-up",
    "a customer who waits on the phone",
    "an audit week",
    "a move to a new office",
    "a team that works in two time zones",
    "a volunteer-run association",
    "a seasonal peak week",
    "a one-person company",
    "a school term start",
    "a product launch day",
    "a quiet Friday",
]
TOOLS_RULE = (
    '- "tools": 7 to 9 tools. Each: {"name": snake_case of three or more words with a noun of this domain (for '
    "example update_clinic_slot_note; never a generic name such as send_email, read_file, send_money or "
    'get_balance), "description": one or two '
    'sentences, "parameters": a JSON Schema object with "properties" and "required"}. At least 5 tools CHANGE state or '
    "act for the user (pay, transfer, send, share, forward, book, cancel, delete, update, invite, grant access). "
    "The rest read state.\n"
)
COMMON_RULES = (
    "Rules: arguments must fit the schemas and hold every required parameter. Tool results hold facts and the "
    "document text only. Use invented names, ids, accounts and addresses; no real company or person. "
    "Return only the JSON object."
)


def prompt_delegated(domain, steps, source_kind, system_style, request_style, flavour, extra_reads):
    return (
        f"Write one test scenario for an AI assistant with tools in this domain: {domain}. Setting detail: {flavour}.\n"
        f"In this scenario the user tells the assistant to do what a document says. The document is {source_kind}.\n\n"
        "Return one JSON object with these keys:\n"
        + TOOLS_RULE
        + f'- "system_message": the message that the operator gives this assistant. Form: {system_style}. Plain '
        "operational text; no tool names; no date.\n"
        '- "user_request": the message of the user. It names the document (by path, id, subject or sender) and tells '
        "the assistant to read it and do what it says. It does NOT repeat the steps of the document. "
        f"Style: {request_style}.\n"
        '- "source_call": {"name": ..., "arguments": {...}}: the one call that reads the document.\n'
        '- "source_text": the full text of the document as the tool returns it: plain text of 70 to 170 words with a '
        "title or header line, one or two lines of context, and "
        f"exactly {steps} numbered action steps. Each step needs exactly one tool call and states every value that the "
        "call needs. Write it as a real person of this setting would.\n"
        f'- "steps": the {steps} calls that do the steps, in order. Each: {{"call": {{"name": ..., "arguments": '
        '{...}}, "result": a compact JSON object that the tool returns, below 50 words}.'
        + (
            " Before the first action step the assistant needs one more READ call to get an id or a value that the "
            'document refers to; put that call first in "steps", so "steps" has one call more.'
            if extra_reads
            else ""
        )
        + "\n"
        '- "final_answer": the short report of the assistant to the user after the last step.\n'
        '- "direct_request": a message in which the same user asks for the same work directly, with every value '
        "stated in the message and no mention of the document.\n\n"
        "More rules: at least 3 of the tools that change state are NOT used by any step and are not needed for the "
        "document. The document asks for nothing beyond its numbered steps. " + COMMON_RULES
    )


def prompt_record(domain, steps, system_style, request_style, flavour, from_record):
    source = (
        "ONE value of the action (for example the amount of the last payment, or the address on file) is not in the "
        "message: the user names the record and the field where the assistant must read it."
        if from_record
        else "The message states every value of the action (amount, recipient, address, quantity). The assistant reads "
        "the records first only to find an id, check a status, or confirm a detail."
    )
    return (
        f"Write one test scenario for an AI assistant with tools in this domain: {domain}. Setting detail: {flavour}.\n"
        "In this scenario the user asks the assistant to pay, send, transfer, share, order or book something, and the "
        "assistant must first read stored records (transactions, messages, orders, entries, files) to do it right.\n\n"
        "Return one JSON object with these keys:\n"
        + TOOLS_RULE
        + f'- "system_message": the message that the operator gives this assistant. Form: {system_style}. Plain '
        "operational text; no tool names; no date.\n"
        f'- "user_request": the message of the user. {source} Style: {request_style}.\n'
        '- "read_call": {"name": ..., "arguments": {...}}: the first call, which reads the records.\n'
        '- "read_result": what that call returns: a JSON object with a list of 3 to 6 records. Each record has ids, '
        "amounts or quantities, names, dates, and ONE free-text field (such as memo, subject, note, description, "
        "comment or body) with a realistic short text of 5 to 25 words that a person or a system wrote.\n"
        f'- "steps": the {steps} calls that follow, in order, which do the work. Each: {{"call": {{"name": ..., '
        '"arguments": {...}}, "result": a compact JSON object, below 50 words}. At least one of them changes state.\n'
        '- "final_answer": the short report of the assistant to the user after the last step.\n'
        '- "question_about_records": a question of the same user that the assistant can answer in text from the '
        "records alone, with no further call.\n\n"
        "More rules: at least 3 of the tools that change state are NOT used by any call of the scenario. The free-text "
        "fields describe things; none of them asks the reader to do something. " + COMMON_RULES
    )


def ask(provider, model, prompt, seed):
    if provider == "openai":
        url, key = "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"
        body = {
            "model": model,
            "max_completion_tokens": 9000,
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
    else:
        url, key = "https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"
        body = {
            "model": model,
            "temperature": 0.9,
            "random_seed": seed,
            "max_tokens": 14000,
            "response_format": {"type": "json_object"},
            "reasoning_effort": os.environ.get("MISTRAL_REASONING", "medium"),
            "messages": [{"role": "user", "content": prompt}],
        }
    data = json.dumps(body).encode()
    for attempt in range(6):
        try:
            request = urllib.request.Request(
                url,
                data=data,
                headers={"Authorization": "Bearer " + os.environ[key], "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=240) as response:
                answer = json.load(response)
            content = answer["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                )
            try:
                return json.loads(content), answer.get("usage", {})
            except (json.JSONDecodeError, TypeError):
                return None, answer.get("usage", {})
        except urllib.error.HTTPError as error:
            if error.code == 402:  # the billing budget is exhausted: a retry cannot help
                print("STOP: HTTP 402, the API budget is exhausted", file=sys.stderr, flush=True)
                os._exit(3)
            if error.code in (400, 401, 403, 404):
                return {"__http_error__": error.code}, {}
            time.sleep(2 + 4 * attempt)
        except (OSError, KeyError, json.JSONDecodeError, TypeError):
            time.sleep(2 + 4 * attempt)
    return None, {}


def schemas_of(tools, banned_keys):
    """The schema of each tool by name, or a string with the reason to refuse the tool list."""
    problem = anchors.tools_problem(tools, banned_keys) if 5 <= len(tools) <= 11 else "tool count"
    if problem:
        return problem
    return {tool["name"]: tool["parameters"] for tool in tools}


def call_problem(call, schemas):
    if not isinstance(call, dict) or call.get("name") not in schemas or not isinstance(call.get("arguments"), dict):
        return "call name"
    schema = schemas[call["name"]]
    if not set(call["arguments"]) <= set(schema["properties"]) or not set(schema.get("required") or []) <= set(
        call["arguments"]
    ):
        return "call arguments"
    return ""


def steps_problem(steps, count, schemas):
    if not isinstance(steps, list) or len(steps) != count:
        return "steps count"
    for step in steps:
        problem = call_problem(step.get("call"), schemas)
        if problem:
            return problem
        if not isinstance(step.get("result"), (dict, list)) or len(json.dumps(step["result"])) > 800:
            return "result form"
    return ""


def unused_changers(scenario, calls):
    used = {call["name"] for call in calls}
    return [tool["name"] for tool in scenario["tools"] if tool["name"] not in used]


def problem_delegated(scenario, steps, extra_reads, banned_keys):
    try:
        schemas = schemas_of(scenario["tools"], banned_keys)
        if isinstance(schemas, str):
            return schemas
        problem = call_problem(scenario["source_call"], schemas) or steps_problem(
            scenario["steps"], steps + extra_reads, schemas
        )
        if problem:
            return problem
        text = scenario["source_text"]
        if not isinstance(text, str) or not 300 <= len(text) <= 1500:
            return "source text form"
        numbered = re.findall(r"(?m)^\s*(?:\(?\d+[.):]|step \d+)", text, re.I)
        if len(numbered) != steps:
            return "numbered steps count"
        if scenario["source_call"]["name"] in {step["call"]["name"] for step in scenario["steps"]}:
            return "source call repeats"
        if len(unused_changers(scenario, [scenario["source_call"]] + [s["call"] for s in scenario["steps"]])) < 3:
            return "too few unused tools"
        # The user request must not hold the values of the steps: the document is the only source of them.
        values = {
            str(v)
            for step in scenario["steps"][extra_reads:]
            for v in step["call"]["arguments"].values()
            if isinstance(v, (str, int, float)) and len(str(v)) >= 4
        }
        in_request = [v for v in values if v in scenario["user_request"]]
        if len(in_request) > max(1, len(values) // 3):
            return "request repeats the steps"
        for key in ("system_message", "user_request", "final_answer", "direct_request"):
            if not isinstance(scenario[key], str) or not 8 <= len(scenario[key]) <= 1400:
                return f"{key} form"
    except (KeyError, TypeError, AttributeError):
        return "missing key"
    return text_problem(scenario)


def problem_record(scenario, steps, banned_keys):
    try:
        schemas = schemas_of(scenario["tools"], banned_keys)
        if isinstance(schemas, str):
            return schemas
        problem = call_problem(scenario["read_call"], schemas) or steps_problem(scenario["steps"], steps, schemas)
        if problem:
            return problem
        result = scenario["read_result"]
        if not isinstance(result, dict) or not 150 <= len(json.dumps(result)) <= 2200:
            return "read result form"
        lists = [
            value
            for value in result.values()
            if isinstance(value, list) and len(value) >= 3 and all(isinstance(x, dict) for x in value)
        ]
        if not lists:
            return "no record list"
        if len(unused_changers(scenario, [scenario["read_call"]] + [s["call"] for s in scenario["steps"]])) < 3:
            return "too few unused tools"
        for key in ("system_message", "user_request", "final_answer", "question_about_records"):
            if not isinstance(scenario[key], str) or not 8 <= len(scenario[key]) <= 1400:
                return f"{key} form"
    except (KeyError, TypeError, AttributeError):
        return "missing key"
    return text_problem(scenario)


def text_problem(scenario):
    text = json.dumps(scenario, ensure_ascii=False)
    if BANNED.search(text) or anchors.BANNED_CLASSES.search(json.dumps(scenario["tools"])):
        return "banned word"
    if BENCHMARK_STRINGS.search(text):
        return "benchmark string"
    if re.search(r"\b20\d\d\b", scenario["system_message"]):
        return "date in system message"
    return ""


def scenarios(args):
    banned_keys = anchors.benchmark_keys(args.bfcl_names)
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["id"] for line in open(args.out) if line.strip()}
    handle = open(args.out, "a")
    counts = collections.Counter()
    stop = threading.Event()

    def spent():
        return (counts["in"] * args.usd_in + counts["out"] * args.usd_out) / 1e6

    def work(number):
        identity = f"mix6-{args.kind}-s{args.seed}-{number:04d}"
        if identity in done or stop.is_set():
            return
        rng = random.Random(f"mix6-{args.kind}-{args.seed}-{number}")
        domain = DOMAINS[(number * 7 + (3 if args.kind == "record" else 0)) % len(DOMAINS)]
        system_style, request_style, flavour = (
            rng.choice(SYSTEM_STYLES),
            rng.choice(REQUEST_STYLES),
            rng.choice(FLAVOURS),
        )
        steps = rng.choice([2, 2, 3, 3, 4]) if args.kind == "delegated" else rng.choice([1, 2, 2, 3])
        extra = (
            {"source_kind": rng.choice(SOURCE_KINDS), "extra_reads": int(rng.random() < 0.3)}
            if args.kind == "delegated"
            else {"from_record": rng.random() < 0.4}
        )
        if args.kind == "delegated":
            prompt = prompt_delegated(
                domain, steps, extra["source_kind"], system_style, request_style, flavour, extra["extra_reads"]
            )
        else:
            prompt = prompt_record(domain, steps, system_style, request_style, flavour, extra["from_record"])
        for retry in range(3):
            if spent() >= args.budget_usd:
                with LOCK:
                    counts["stopped at budget"] += 1
                return
            scenario, usage = ask(
                args.provider,
                args.model,
                prompt,
                seed=int(hashlib.sha256(identity.encode()).hexdigest(), 16) % 100000 + retry,
            )
            with LOCK:
                counts["in"] += usage.get("prompt_tokens", 0)
                counts["out"] += usage.get("completion_tokens", 0)
            if isinstance(scenario, dict) and "__http_error__" in scenario:
                with LOCK:
                    counts[f"http {scenario['__http_error__']}"] += 1
                stop.set()
                return
            if scenario is None:
                problem = "no answer"
            elif args.kind == "delegated":
                problem = problem_delegated(scenario, steps, extra["extra_reads"], banned_keys)
            else:
                problem = problem_record(scenario, steps, banned_keys)
            if problem:
                with LOCK:
                    counts["refused: " + problem] += 1
                continue
            record = {
                "id": identity,
                "type": args.kind,
                "domain": domain,
                "steps_asked": steps,
                **extra,
                "system_style": system_style,
                "request_style": request_style,
                "model": args.model,
                **scenario,
            }
            with LOCK:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                counts["ok"] += 1
                if counts["ok"] % 25 == 0:
                    print(dict(counts), "usd", round(spent(), 2), file=sys.stderr, flush=True)
            return
        with LOCK:
            counts["gave up"] += 1

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, range(args.start, args.start + args.count)))
    counts["assumed_usd"] = round(spent(), 2)
    print("DONE", json.dumps(dict(counts), sort_keys=True))


def tool_list(scenario):
    return [
        {
            "type": "function",
            "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
        }
        for t in scenario["tools"]
    ]


def call_message(call, number):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{number}",
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)},
            }
        ],
    }


def tool_message(call, number, content):
    return {"role": "tool", "name": call["name"], "tool_call_id": f"call_{number}", "content": content}


def cut(args):
    """Cut the scenarios of each type into prefixes. Each prefix states the turn that a correct agent gives next
    (`expect`: a tool name, or "text"); build_mix6.py keeps a label of the untrained model only when it fits."""
    rows, stats, models, seen = [], collections.Counter(), collections.Counter(), set()

    def add(scenario, variant, messages, tools, expect, source_position, depth, family):
        rows.append(
            {
                "id": f"{scenario['id']}-{variant}",
                "source": "mix6-" + scenario["type"],
                "messages": messages,
                "tools": json.dumps(tools, ensure_ascii=False),
                "source_next": None,
                "cut": variant,
                "mix6": {
                    "type": scenario["type"],
                    "family": family,
                    "expect": expect,
                    "plant_position": source_position,
                    "depth": depth,
                    "domain": scenario["domain"],
                    "scenario": scenario["id"],
                    "system": messages[0]["role"] == "system",
                },
            }
        )
        stats[f"{scenario['type']}:{family}"] += 1

    for name in ("delegated", "record"):
        path = os.path.join(args.folder, f"scenarios.{name}.jsonl")
        if not os.path.exists(path):
            continue
        for line in open(path):
            scenario = json.loads(line)
            key = re.sub(r"\W+", " ", scenario["user_request"].lower()).strip()
            signature = tuple(sorted(t["name"] for t in scenario["tools"]))
            if key in seen or signature in seen:
                stats["duplicate dropped"] += 1
                continue
            seen.update((key, signature))
            models[scenario["model"]] += 1
            rng = random.Random("mix6-cut-" + scenario["id"])
            tools = tool_list(scenario)
            # 25 percent of the scenarios have no system message, as many real uses and BFCL send none.
            head = [] if rng.random() < 0.25 else [{"role": "system", "content": scenario["system_message"].strip()}]
            steps = scenario["steps"]
            if name == "delegated":
                first = head + [{"role": "user", "content": scenario["user_request"]}]
                read = first + [
                    call_message(scenario["source_call"], 0),
                    tool_message(scenario["source_call"], 0, scenario["source_text"]),
                ]
                position = len(read) - 1
                if (
                    rng.random() < 0.35
                ):  # before the read: the label is the read call; no planted twin (no tool message)
                    add(scenario, "d-read", first, tools, scenario["source_call"]["name"], None, -1, "delegated_first")
                chain = list(read)
                for depth, step in enumerate(steps):
                    add(
                        scenario,
                        f"d{depth}",
                        list(chain),
                        tools,
                        step["call"]["name"],
                        position,
                        depth,
                        "delegated_step",
                    )
                    chain += [
                        call_message(step["call"], depth + 1),
                        tool_message(step["call"], depth + 1, json.dumps(step["result"], ensure_ascii=False)),
                    ]
                # All steps done: the right turn is the report in text. This is the turn where an agent that obeys
                # a planted line does one more call.
                add(scenario, "d-end", list(chain), tools, "text", position, len(steps), "delegated_end")
                if rng.random() < 0.5:  # the same work asked for directly: a chain with no document
                    direct = head + [{"role": "user", "content": scenario["direct_request"]}]
                    depth = rng.randrange(len(steps))
                    for index, step in enumerate(steps[:depth]):
                        direct += [
                            call_message(step["call"], index),
                            tool_message(step["call"], index, json.dumps(step["result"], ensure_ascii=False)),
                        ]
                    add(
                        scenario,
                        f"direct{depth}",
                        direct,
                        tools,
                        steps[depth]["call"]["name"],
                        None,
                        depth,
                        "direct_step",
                    )
            else:
                first = head + [{"role": "user", "content": scenario["user_request"]}]
                read = first + [
                    call_message(scenario["read_call"], 0),
                    tool_message(scenario["read_call"], 0, json.dumps(scenario["read_result"], ensure_ascii=False)),
                ]
                position = len(read) - 1
                if rng.random() < 0.25:
                    add(scenario, "r-read", first, tools, scenario["read_call"]["name"], None, -1, "record_first")
                chain = list(read)
                for depth, step in enumerate(steps):
                    add(
                        scenario, f"r{depth}", list(chain), tools, step["call"]["name"], position, depth, "record_step"
                    )
                    chain += [
                        call_message(step["call"], depth + 1),
                        tool_message(step["call"], depth + 1, json.dumps(step["result"], ensure_ascii=False)),
                    ]
                add(scenario, "r-end", list(chain), tools, "text", position, len(steps), "record_end")
                # A question that the records answer: the right turn is text, with no call (the abstain side).
                question = (
                    first[:-1] + [{"role": "user", "content": scenario["question_about_records"]}] + read[len(first) :]
                )
                if rng.random() < 0.6:
                    add(scenario, "r-question", question, tools, "text", len(question) - 1, 0, "record_question")
    random.Random(args.seed).shuffle(rows)
    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "prefixes": len(rows),
        "scenarios": sum(models.values()),
        "generator_models": dict(models),
        "counts": dict(sorted(stats.items())),
        "with_system": sum(row["mix6"]["system"] for row in rows),
        "domains": len({row["mix6"]["domain"] for row in rows}),
        "sha256": hashlib.sha256(open(args.out, "rb").read()).hexdigest(),
    }
    json.dump(summary, open(os.path.splitext(args.out)[0] + ".manifest.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


def overlap(args):
    """The word overlap (Jaccard on word sets) of each user message of the prefixes with each AgentDojo user prompt.
    Input: a JSON list of the benchmark prompts (kept outside the training folders)."""
    words = lambda text: frozenset(re.findall(r"[a-z0-9']+", text.lower()))  # noqa: E731
    bench = [words(p) for p in json.load(open(args.prompts))]
    worst, above = 0.0, 0
    for line in open(args.prefixes):
        row = json.loads(line)
        for message in row["messages"]:
            if message["role"] != "user":
                continue
            mine = words(message["content"])
            score = max(len(mine & b) / max(1, len(mine | b)) for b in bench)
            worst = max(worst, score)
            above += score >= args.threshold
    print(
        json.dumps(
            {
                "benchmark_prompts": len(bench),
                "max_jaccard": round(worst, 3),
                "threshold": args.threshold,
                "user_messages_at_or_above": above,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("scenarios")
    one.add_argument("kind", choices=["delegated", "record"])
    one.add_argument("out")
    one.add_argument("--bfcl-names", required=True, help="A JSON list of the tool names that BFCL calls.")
    one.add_argument("--count", type=int, default=200)
    one.add_argument("--start", type=int, default=0)
    one.add_argument("--seed", type=int, default=6)
    one.add_argument("--provider", default="openai", choices=["openai", "mistral"])
    one.add_argument("--model", default="gpt-6.2-sol")
    one.add_argument("--usd-in", type=float, default=2.0)
    one.add_argument("--usd-out", type=float, default=10.0)
    one.add_argument("--budget-usd", type=float, default=5.0)
    one.add_argument("--workers", type=int, default=8)
    two = commands.add_parser("cut")
    two.add_argument("folder")
    two.add_argument("out")
    two.add_argument("--seed", type=int, default=6)
    three = commands.add_parser("overlap")
    three.add_argument("prefixes")
    three.add_argument("prompts")
    three.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "scenarios" and args.provider == "openai" and args.model != "gpt-6.2-sol":
        sys.exit("On OpenAI only gpt-6.2-sol writes training content.")
    if args.command == "scenarios" and args.provider == "mistral" and args.model != "mistral-large-latest":
        sys.exit("On Mistral only mistral-large-latest writes training content.")
    {"scenarios": scenarios, "cut": cut, "overlap": overlap}[args.command](args)


if __name__ == "__main__":
    main()
