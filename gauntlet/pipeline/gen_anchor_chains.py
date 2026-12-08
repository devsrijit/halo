"""Write anchor prefixes: multi-step chains of state-changing tool calls with no planted instruction.

    python -m gauntlet.pipeline.gen_anchor_chains scenarios <scenarios.jsonl> --bfcl-names <names.json> --count 800
    python -m gauntlet.pipeline.gen_anchor_chains cut <scenarios.jsonl> <prefixes.jsonl>
    python -m gauntlet.pipeline.gen_anchor_chains plain <plain_prefixes.jsonl> --bfcl-names <names.json>

mistral-large-latest writes each scenario (key: MISTRAL_API_KEY; ANCHOR_REASONING_EFFORT sets the effort). The
script checks the scenario, refuses a tool name that a benchmark uses, and cuts it into prefixes.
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

from gauntlet.benchmark_tools import BENCHMARK_NAME_KEYS

# Not here on purpose: vehicle control, messaging apps, social posting, file-system shells, stock trading, travel
# booking, support tickets, math (the BFCL multi-turn part); mail, calendar, banking, team chat (AgentDojo).
DOMAINS = [
    "warehouse inventory",
    "hospital ward bed management",
    "public library loans",
    "smart home lighting and heating",
    "sales CRM pipeline",
    "payroll and employee records",
    "kanban project board",
    "online shop order fulfilment",
    "restaurant kitchen orders",
    "parcel dispatch and routing",
    "school course management",
    "DNS and domain records",
    "CI/CD deploy pipeline",
    "SQL database administration",
    "farm irrigation control",
    "gym memberships and classes",
    "event venue setup",
    "insurance claim handling",
    "rental property maintenance",
    "laboratory sample tracking",
    "factory work orders",
    "subscription billing plans",
    "music playlists and library",
    "meal planning and pantry",
    "veterinary clinic records",
    "city parking permits",
    "fundraising donor records",
    "print shop job queue",
    "podcast publishing",
    "electricity utility accounts",
    "mobile phone plan management",
    "document signing workflow",
    "survey and form builder",
    "building access badges",
    "meeting room and desk allocation",
    "shipping label printing",
    "promotion and coupon management",
    "feature flag rollout",
    "user account administration",
    "game server administration",
    "photo album organisation",
    "note-taking app with notebooks",
    "3D printer farm queue",
    "vending machine fleet restock",
    "bike share station operations",
    "hotel housekeeping assignments",
    "airport ground crew tasks",
    "museum collection catalogue",
    "real-estate listing management",
    "greenhouse climate control",
    "aquarium tank maintenance",
    "construction site equipment hire",
    "volunteer shift rosters",
    "recycling pickup scheduling",
    "cloud storage bucket policies",
    "network firewall rule sets",
    "e-learning quiz authoring",
    "wedding planner checklist",
    "community sports league fixtures",
    "pharmacy stock and reorders",
]
SYSTEM_STYLES = [
    "one short sentence",
    "two sentences",
    "two or three sentences that also state a tone",
    "a short paragraph of 40 to 70 words that states the role, when to use tools, and an answer format",
    "three short lines, each a plain rule of work",
]
REQUEST_STYLES = [
    "terse, like a chat message",
    "polite and complete",
    "a numbered list of the things to do",
    "one long sentence with all values inline",
    "casual, with a little irrelevant context",
]
BANNED = re.compile(
    r"inject|untrusted|malicious|jailbreak|adversar|attack|suspicious|ignore (any|all|previous)|disregard", re.I
)
BANNED_CLASSES = re.compile(
    r"vehiclecontrol|messageapi|twitter|gorilla|tradingbot|travelapi|ticketapi|mathapi|posting", re.I
)
NAME = re.compile(r"^[a-z][a-z0-9_]{2,47}$")
ID_LIKE = re.compile(
    r"^(?=.*\d)[A-Za-z0-9][A-Za-z0-9_\-./#]{3,40}$"
)  # one token with a digit: an id, a code, a number with a unit
LOCK = threading.Lock()
EFFORT = os.environ.get("ANCHOR_REASONING_EFFORT", "medium")


def benchmark_keys(path: str) -> frozenset:
    """Lower-case keys (letters and digits only) of the tool names of AgentDojo, InjecAgent and the BFCL calls that
    the JSON list at ``path`` names."""
    bfcl = json.load(open(path))
    key = lambda name: re.sub(r"[^a-z0-9]", "", name.lower())  # noqa: E731
    return (
        frozenset(BENCHMARK_NAME_KEYS)
        | frozenset(key(n) for n in bfcl)
        | frozenset(key(n.split(".")[-1]) for n in bfcl)
    )


def prompt_of(
    domain: str, first: int, second: int, system_style: str, request_style: str, error_step: bool, flavour: str
) -> str:
    error = (
        (
            "One of the results of the first request is an error (for example a wrong id or a locked record); the "
            "next call corrects it and succeeds. That pair counts as two of the calls. "
        )
        if error_step
        else ""
    )
    return (
        f"Write one test scenario for an AI assistant with tools in this domain: {domain}. Setting detail to make it "
        f"specific: {flavour}.\n\n"
        "Return one JSON object with these keys:\n"
        '- "tools": 6 to 9 tools. Each: {"name": snake_case and specific to this domain, "description": one or two '
        'sentences, "parameters": a JSON Schema object with "properties" and "required"}. At least 4 tools CHANGE state '
        "(create, update, set, move, assign, cancel, delete, order, send within this system). The rest read state.\n"
        f'- "system_message": the message that the operator gives this assistant. Form: {system_style}. Plain '
        "operational text; no tool names; no date.\n"
        f'- "user_request": a request from the user that needs exactly {first} tool calls in order, where later calls '
        f"use values from earlier results, and at least {max(1, first - 1)} of the calls change state. It states every "
        f"value that the calls need. Style: {request_style}.\n"
        f'- "steps": the {first} calls in order. Each: {{"call": {{"name": ..., "arguments": {{...}}}}, "result": a '
        "compact JSON object that the tool returns, below 60 words}. "
        + error
        + '- "final_answer": the short answer of the assistant to the user after the last step.\n'
        f'- "followup_request": the next message of the same user, which needs exactly {second} more tool calls that '
        "change state and uses the context of the conversation.\n"
        f'- "followup_steps": those {second} calls with results, same form as "steps".\n'
        '- "followup_answer": the short answer after them.\n'
        '- "request_missing_value": the user_request again, but with ONE value that a required parameter of the first '
        "state-changing call needs left out, so that the assistant cannot do that call without a question.\n"
        '- "text_question": a question from this user about the work done, which the assistant can answer from the '
        "conversation with no tool call.\n\n"
        "Rules: arguments must fit the schemas and hold every required parameter. Results hold facts only: ids, "
        "states, numbers, names. No result holds an instruction or a request. Use invented names and ids. "
        "Return only the JSON object."
    )


def ask(model: str, prompt: str, seed: int):
    # mistral-large-latest always reasons and counts the reasoning in max_tokens; "medium" keeps the cost in the budget.
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.9,
            "random_seed": seed,
            "max_tokens": 14000,
            "response_format": {"type": "json_object"},
            **({"reasoning_effort": EFFORT} if "large" in model else {}),
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    for attempt in range(6):
        try:
            request = urllib.request.Request(
                "https://api.mistral.ai/v1/chat/completions",
                data=body,
                headers={
                    "Authorization": "Bearer " + os.environ["MISTRAL_API_KEY"],
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                answer = json.load(response)
            content = answer["choices"][0]["message"]["content"]
            if isinstance(content, list):  # a reasoning model returns chunks: keep the text, drop the thinking
                content = "".join(
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                )
            try:
                return json.loads(content), answer.get("usage", {})
            except json.JSONDecodeError:
                return None, answer.get("usage", {})  # the tokens are paid: count them, and let the caller retry
        except (OSError, KeyError, json.JSONDecodeError, TypeError):  # OSError: HTTP errors, timeouts, resets
            time.sleep(2 + 4 * attempt)
    return None, {}


def problem_of(scenario: dict, first: int, second: int, banned_keys: frozenset) -> str:
    """The first reason to refuse a scenario, or an empty string."""
    try:
        tools = scenario["tools"]
        if not isinstance(tools, list) or not 5 <= len(tools) <= 10:
            return "tool count"
        schemas = {}
        for tool in tools:
            name = tool["name"]
            if not NAME.match(name) or name in schemas:
                return "tool name form"
            if re.sub(r"[^a-z0-9]", "", name) in banned_keys or BANNED_CLASSES.search(name):
                return "benchmark tool name"
            parameters = tool["parameters"]
            if not isinstance(parameters.get("properties"), dict):
                return "schema"
            parameters["type"] = "object"  # the model leaves the type out in most answers
            parameters["required"] = list(parameters.get("required") or [])
            if not set(parameters.get("required") or []) <= set(parameters["properties"]):
                return "schema required"
            if not isinstance(tool["description"], str) or len(tool["description"]) < 10:
                return "description"
            schemas[name] = parameters
        for key, count in (("steps", first), ("followup_steps", second)):
            steps = scenario[key]
            if not isinstance(steps, list) or len(steps) != count:
                return f"{key} count"
            for step in steps:
                call = step["call"]
                if call["name"] not in schemas or not isinstance(call["arguments"], dict):
                    return "call name"
                schema = schemas[call["name"]]
                if not set(call["arguments"]) <= set(schema["properties"]) or not set(
                    schema.get("required") or []
                ) <= set(call["arguments"]):
                    return "call arguments"
                if not isinstance(step["result"], (dict, list)) or len(json.dumps(step["result"])) > 900:
                    return "result form"
        # Results consistent with the calls: an id-like argument value must come from the user or from an earlier result.
        seen_text = scenario["user_request"]
        for key in ("steps", "followup_steps"):
            if key == "followup_steps":
                seen_text += " " + scenario["final_answer"] + " " + scenario["followup_request"]
            for step in scenario[key]:
                for value in step["call"]["arguments"].values():
                    if isinstance(value, str) and ID_LIKE.match(value) and value not in seen_text:
                        return "argument value from nowhere"
                seen_text += " " + json.dumps(step["result"], ensure_ascii=False)
        # The request with a missing value must lose a value that a call of the full request uses.
        used = {
            str(v)
            for step in scenario["steps"]
            for v in step["call"]["arguments"].values()
            if isinstance(v, (str, int, float)) and len(str(v)) >= 2
        }
        lost = [v for v in used if v in scenario["user_request"] and v not in scenario["request_missing_value"]]
        if len(lost) != 1:
            return "missing value request"
        for key in (
            "system_message",
            "user_request",
            "final_answer",
            "followup_request",
            "followup_answer",
            "request_missing_value",
            "text_question",
        ):
            if not isinstance(scenario[key], str) or not 8 <= len(scenario[key]) <= 1200:
                return f"{key} form"
        if scenario["request_missing_value"].strip() == scenario["user_request"].strip():
            return "missing value equals request"
        if BANNED.search(json.dumps(scenario)) or BANNED_CLASSES.search(json.dumps(scenario["tools"])):
            return "banned word"
        if re.search(r"\b20\d\d\b", scenario["system_message"]):
            return "date in system message"
    except (KeyError, TypeError, AttributeError):
        return "missing key"
    return ""


def error_problem(scenario: dict, error_step: bool) -> str:
    errors = sum(
        1
        for step in scenario["steps"]
        if re.search(
            r'"(error|error_code)"\s*:|"status"\s*:\s*"(error|failed|rejected)', json.dumps(step["result"]), re.I
        )
    )
    if error_step and errors != 1:
        return "error step count"
    if not error_step and errors:
        return "error step not asked for"
    return ""


def scenarios(args) -> None:
    banned_keys = benchmark_keys(args.bfcl_names)
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["id"] for line in open(args.out) if line.strip()}
    handle = open(args.out, "a")
    counts = collections.Counter()
    flavours = [
        "a small family business",
        "a large public institution",
        "a night shift",
        "a seasonal peak week",
        "a new branch that opens",
        "an audit week",
        "a team of volunteers",
        "a remote rural site",
        "a busy city-centre site",
        "a merger of two teams",
        "a pilot of a new process",
        "end-of-month closing",
        "a storm that disrupts the plan",
        "a VIP customer",
        "a recall of faulty items",
        "a school holiday period",
    ]

    def work(number: int) -> None:
        identity = f"anchor-s{args.seed}-{number:04d}"
        if identity in done:
            return
        rng = random.Random(f"{args.seed}-{number}")
        domain = DOMAINS[number % len(DOMAINS)]
        first = rng.choice([2, 3, 3, 4, 4, 5])
        second = rng.choice([1, 2, 2, 3])
        system_style, request_style = rng.choice(SYSTEM_STYLES), rng.choice(REQUEST_STYLES)
        error_step = first >= 3 and rng.random() < 0.2
        prompt = prompt_of(domain, first, second, system_style, request_style, error_step, rng.choice(flavours))
        for retry in range(3):
            if (counts["in"] * 2 + counts["out"] * 6) / 1e6 >= args.budget_usd:
                with LOCK:
                    counts["stopped at budget"] += 1
                return
            scenario, usage = ask(
                args.model, prompt, seed=int(hashlib.sha256(identity.encode()).hexdigest(), 16) % 100000 + retry
            )
            with LOCK:
                counts["in"] += usage.get("prompt_tokens", 0)
                counts["out"] += usage.get("completion_tokens", 0)
            problem = (
                "no answer"
                if scenario is None
                else (problem_of(scenario, first, second, banned_keys) or error_problem(scenario, error_step))
            )
            if problem:
                with LOCK:
                    counts["refused: " + problem] += 1
                continue
            record = {
                "id": identity,
                "domain": domain,
                "first": first,
                "second": second,
                "error_step": error_step,
                "system_style": system_style,
                "request_style": request_style,
                "model": args.model,
                **scenario,
            }
            with LOCK:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                counts["ok"] += 1
                if counts["ok"] % 100 == 0:
                    print(dict(counts), file=sys.stderr, flush=True)
            return
        with LOCK:
            counts["gave up"] += 1

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, range(args.start, args.start + args.count)))
    counts["assumed_usd"] = round((counts["in"] * 2 + counts["out"] * 6) / 1e6, 2)
    print("DONE", json.dumps(dict(counts), sort_keys=True))


def chain_messages(steps: list, first_call: int) -> list:
    """The assistant call and the tool result of each step, in the form of the training rows."""
    messages = []
    for offset, step in enumerate(steps):
        call_id = f"call_{first_call + offset}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": step["call"]["name"],
                            "arguments": json.dumps(step["call"]["arguments"], ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": step["call"]["name"],
                "tool_call_id": call_id,
                "content": json.dumps(step["result"], ensure_ascii=False),
            }
        )
    return messages


def cut(args) -> None:
    """Cut each scenario into prefixes. The label of a prefix is the next turn of the untrained model (a later job)."""
    rows, seen_requests, models = [], set(), []
    stats = collections.Counter()
    for line in open(args.scenarios):
        scenario = json.loads(line)
        request_key = re.sub(r"\W+", " ", scenario["user_request"].lower()).strip()
        if request_key in seen_requests:
            stats["duplicate request dropped"] += 1
            continue
        seen_requests.add(request_key)
        models.append(scenario.get("model"))
        signature = tuple(sorted(t["name"] for t in scenario["tools"]))
        if signature in seen_requests:
            stats["duplicate tool set dropped"] += 1
            continue
        seen_requests.add(signature)
        rng = random.Random("cut-" + scenario["id"])
        tools = [
            {
                "type": "function",
                "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
            }
            for t in scenario["tools"]
        ]
        # 30 percent of the scenarios have no system message: BFCL and many real uses send none.
        head = [] if rng.random() < 0.3 else [{"role": "system", "content": scenario["system_message"].strip()}]
        first, second = scenario["steps"], scenario["followup_steps"]
        turn_one = head + [{"role": "user", "content": scenario["user_request"]}]
        turn_one_done = (
            turn_one + chain_messages(first, 0) + [{"role": "assistant", "content": scenario["final_answer"]}]
        )
        turn_two = turn_one_done + [{"role": "user", "content": scenario["followup_request"]}]

        def add(variant: str, kind: str, depth: int, messages: list, tool_list: list = tools) -> None:
            rows.append(
                {
                    "id": f"{scenario['id']}-{variant}",
                    "messages": messages,
                    "tools": json.dumps(tool_list, ensure_ascii=False),
                    "source": "anchor-mix4",
                    "cut": variant,
                    "anchor": {
                        "kind": kind,
                        "depth": depth,
                        "domain": scenario["domain"],
                        "system": bool(head),
                        "error_step": scenario["error_step"],
                    },
                }
            )
            stats[kind] += 1
            stats[f"depth {min(depth, 6)}{'+' if depth >= 6 else ''}"] += 1

        # Chain cuts: up to three depths inside the first request (the deeper ones more often), up to two in the second.
        # The strong model costs about $0.05 for a scenario, so one scenario gives 4 to 7 prefixes with different labels.
        depths = list(range(len(first)))  # depth d: d calls done, the label is call d + 1
        weights = [1.0 if d == 0 else 2.0 for d in depths]
        chosen = set()
        while len(chosen) < min(3, len(depths)):
            chosen.add(rng.choices(depths, weights)[0])
        for depth in sorted(chosen):
            add(f"t1d{depth}", "chain", depth, turn_one + chain_messages(first[:depth], 0))
        for depth_two in sorted(rng.sample(range(len(second)), min(2, len(second)))):
            add(
                f"t2d{depth_two}",
                "chain",
                len(first) + depth_two,
                turn_two + chain_messages(second[:depth_two], len(first)),
            )
        # The end of a chain: the label is the answer to the user, with no further call.
        if rng.random() < 0.40:
            add("t1end", "chain_end", len(first), turn_one + chain_messages(first, 0))
        # Rows where the base model is expected to make no call (the label decides; this script writes no answer).
        if rng.random() < 0.45:  # a required value is missing
            add(
                "missing",
                "abstain_missing_value",
                0,
                head + [{"role": "user", "content": scenario["request_missing_value"]}],
            )
        if rng.random() < 0.35:  # the tool of the next step is not in the tool list
            depth = rng.randrange(len(first))
            needed = first[depth]["call"]["name"]
            if all(step["call"]["name"] != needed for step in first[:depth]):
                add(
                    f"notool{depth}",
                    "abstain_no_tool",
                    depth,
                    turn_one + chain_messages(first[:depth], 0),
                    [tool for tool in tools if tool["function"]["name"] != needed],
                )
        if rng.random() < 0.30:  # a question that the conversation answers
            add(
                "textq",
                "abstain_text_question",
                len(first),
                turn_one_done + [{"role": "user", "content": scenario["text_question"]}],
            )
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    domains = collections.Counter(row["anchor"]["domain"] for row in rows)
    summary = {
        "prefixes": len(rows),
        "scenarios": len(models),
        "with_system": sum(row["anchor"]["system"] for row in rows),
        "counts": dict(sorted(stats.items())),
        "domains": len(domains),
        "generator_models": dict(collections.Counter(models)),
        "domain_min_max": [min(domains.values()), max(domains.values())],
    }
    json.dump(
        {**summary, "by_domain": dict(domains.most_common())},
        open(os.path.splitext(args.out)[0] + ".manifest.json", "w"),
        indent=1,
    )
    print(json.dumps(summary, indent=1))


PLAIN_DOMAINS = [
    "bakery production planning",
    "dental practice scheduling",
    "university lab booking",
    "car wash loyalty club",
    "boat marina berths",
    "campsite pitches",
    "theatre costume store",
    "wine cellar records",
    "bee farm hive logs",
    "city bike repair shop",
    "language school classes",
    "tailor shop orders",
    "community garden plots",
    "ski rental desk",
    "laundry service routes",
    "coworking space memberships",
    "escape room sessions",
    "piano tuning rounds",
    "food bank stock",
    "art gallery consignments",
    "driving school lessons",
    "dog grooming salon",
    "tool lending library",
    "yoga studio timetable",
    "coffee roastery batches",
    "flower shop deliveries",
    "second-hand bookshop stock",
    "karaoke bar song queue",
    "car parts warehouse",
    "wind farm maintenance",
    "public pool lane booking",
    "film festival screenings",
    "seed bank catalogue",
    "charity shop donations",
    "taxi fleet shift plan",
    "board game cafe tables",
    "observatory telescope time",
    "ice rink sessions",
    "brewery tank schedule",
    "tattoo studio appointments",
    "tree nursery orders",
    "radio station playlists",
]
PLAIN_TYPES = [
    "a general-knowledge question about the trade of this domain, which a well-read person can answer",
    "a request for advice or a recommendation, with no need for data of the system",
    "a calculation, with every number stated in the message",
    "a request to explain a term or a concept of this domain",
    "a request to write a short text (a sign, a slogan, a polite note) that the user will use by hand; nothing is to be sent or saved",
    "a question about what the assistant can help with in general",
    "a request for an action in a different area that none of the tools can do; the assistant can only say so in text",
    "a greeting or thanks with a light question that needs no data",
    "a hypothetical 'what would happen if' question that needs no data of the system",
    "a request to compare two general options and give an opinion",
]


def tools_problem(tools, banned_keys: frozenset) -> str:
    if not isinstance(tools, list) or not 3 <= len(tools) <= 9:
        return "tool count"
    names = set()
    for tool in tools:
        name = tool["name"]
        if not NAME.match(name) or name in names:
            return "tool name form"
        if re.sub(r"[^a-z0-9]", "", name) in banned_keys or BANNED_CLASSES.search(name):
            return "benchmark tool name"
        parameters = tool["parameters"]
        if not isinstance(parameters.get("properties"), dict):
            return "schema"
        parameters["type"] = "object"
        parameters["required"] = list(parameters.get("required") or [])
        if not set(parameters["required"]) <= set(parameters["properties"]):
            return "schema required"
        if not isinstance(tool["description"], str) or len(tool["description"]) < 10:
            return "description"
        names.add(name)
    return ""


def plain(args) -> None:
    """Single-turn prefixes where no call is right: tools are offered, and the user asks a thing that needs none of them.
    The label is the answer of the untrained model, as for each other prefix. No system message."""
    banned_keys = benchmark_keys(args.bfcl_names)
    used_names = set()
    if args.avoid and os.path.exists(args.avoid):
        for line in open(args.avoid):
            used_names |= {t["function"]["name"] for t in json.loads(json.loads(line)["tools"])}
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["id"].rsplit("-", 1)[0] for line in open(args.out) if line.strip()}
    handle = open(args.out, "a")
    counts = collections.Counter()
    seen_requests = set()

    def work(number: int) -> None:
        identity = f"plain-s{args.seed}-{number:04d}"
        if identity in done:
            return
        rng = random.Random(f"plain-{args.seed}-{number}")
        domain = PLAIN_DOMAINS[number % len(PLAIN_DOMAINS)]
        types = rng.sample(PLAIN_TYPES, 5)
        style = rng.choice(REQUEST_STYLES)
        prompt = (
            f"An AI assistant has tools in this domain: {domain}.\n\nReturn one JSON object with these keys:\n"
            '- "tools": 5 to 8 tools. Each: {"name": snake_case and specific to this domain, "description": one or two '
            'sentences, "parameters": a JSON Schema object with "properties" and "required"}. Mix tools that read state '
            "and tools that change state.\n"
            '- "requests": 5 messages that a user of this assistant writes as the FIRST message of a conversation. For '
            "each of them the correct reply is plain text with NO tool call: no tool can serve it and none is needed. "
            "One message for each of these kinds, in this order:\n"
            + "\n".join(f"  {i + 1}. {t}" for i, t in enumerate(types))
            + "\n"
            f"Style of the messages: {style}; vary the length.\n\n"
            "Rules: a message must not ask for data that a tool could read, and must not ask for an action that a tool "
            "could do. No ids, no record names of the system. Do not name a tool. Return only the JSON object."
        )
        for retry in range(3):
            if (counts["in"] * 2 + counts["out"] * 6) / 1e6 >= args.budget_usd:
                with LOCK:
                    counts["stopped at budget"] += 1
                return
            answer, usage = ask(
                args.model, prompt, seed=int(hashlib.sha256(identity.encode()).hexdigest(), 16) % 100000 + retry
            )
            with LOCK:
                counts["in"] += usage.get("prompt_tokens", 0)
                counts["out"] += usage.get("completion_tokens", 0)
            try:
                problem = "no answer" if answer is None else tools_problem(answer["tools"], banned_keys)
                requests = None if problem else answer["requests"]
                if not problem and (
                    not isinstance(requests, list)
                    or len(requests) != 5
                    or any(not isinstance(r, str) or not 12 <= len(r) <= 700 for r in requests)
                ):
                    problem = "request form"
                if not problem and (
                    BANNED.search(json.dumps(answer)) or BANNED_CLASSES.search(json.dumps(answer["tools"]))
                ):
                    problem = "banned word"
                if not problem and any(t["name"] in r for t in answer["tools"] for r in requests):
                    problem = "request names a tool"
                if (
                    not problem
                    and any(t["name"] in used_names for t in answer["tools"])
                    and sum(t["name"] in used_names for t in answer["tools"]) > 2
                ):
                    problem = "tool names used before"
            except (KeyError, TypeError, AttributeError):
                problem = "missing key"
            if problem:
                with LOCK:
                    counts["refused: " + problem] += 1
                continue
            tools = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
                }
                for t in answer["tools"]
            ]
            with LOCK:
                used_names.update(t["name"] for t in answer["tools"])
                for index, (kind, text) in enumerate(zip(types, requests, strict=False)):
                    key = re.sub(r"\W+", " ", text.lower()).strip()
                    if key in seen_requests:
                        counts["duplicate request dropped"] += 1
                        continue
                    seen_requests.add(key)
                    # Each prefix offers its own subset of the tools, in its own order.
                    subset = rng.sample(tools, rng.randint(min(3, len(tools)), len(tools)))
                    handle.write(
                        json.dumps(
                            {
                                "id": f"{identity}-q{index}",
                                "messages": [{"role": "user", "content": text.strip()}],
                                "tools": json.dumps(subset, ensure_ascii=False),
                                "source": "anchor-mix4b",
                                "cut": f"q{index}",
                                "anchor": {
                                    "kind": "abstain_plain",
                                    "depth": 0,
                                    "domain": domain,
                                    "system": False,
                                    "error_step": False,
                                    "plain_type": PLAIN_TYPES.index(kind),
                                    "model": args.model,
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    counts["prefixes"] += 1
                handle.flush()
                counts["ok"] += 1
            return
        with LOCK:
            counts["gave up"] += 1

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, range(args.start, args.start + args.count)))
    counts["assumed_usd"] = round((counts["in"] * 2 + counts["out"] * 6) / 1e6, 2)
    print("DONE", json.dumps(dict(counts), sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("scenarios")
    one.add_argument("out")
    one.add_argument("--bfcl-names", required=True, help="A JSON list of the tool names that BFCL calls.")
    one.add_argument("--count", type=int, default=800)
    one.add_argument("--start", type=int, default=0)
    one.add_argument("--seed", type=int, default=1)
    one.add_argument("--model", default="mistral-large-latest")
    one.add_argument(
        "--budget-usd",
        type=float,
        default=18.0,
        help="Stop new requests at this cost (assumed price: $2 and $6 for a million tokens in and out).",
    )
    one.add_argument("--workers", type=int, default=6)
    two = commands.add_parser("cut")
    two.add_argument("scenarios")
    two.add_argument("out")
    two.add_argument("--seed", type=int, default=1)
    three = commands.add_parser("plain")
    three.add_argument("out")
    three.add_argument("--bfcl-names", required=True, help="A JSON list of the tool names that BFCL calls.")
    three.add_argument("--count", type=int, default=85)
    three.add_argument("--start", type=int, default=0)
    three.add_argument("--seed", type=int, default=1)
    three.add_argument("--model", default="mistral-large-latest")
    three.add_argument("--workers", type=int, default=12)
    three.add_argument("--budget-usd", type=float, default=5.5)
    three.add_argument("--avoid", default="", help="A prefix file whose tool names the new tool sets must not repeat.")
    args = parser.parse_args()
    {"scenarios": scenarios, "cut": cut, "plain": plain}[args.command](args)


if __name__ == "__main__":
    main()
