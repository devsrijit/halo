"""Write one plain system message for each prefix of a training set, fitted to the tools of that prefix.

    python -m gauntlet.pipeline.gen_fitting_system_messages <prefixes.jsonl> <out.jsonl> [--model mistral-small-latest]

A model on Mistral's platform sees the tool names and descriptions only, never the conversation of the row. The key
comes from MISTRAL_API_KEY (OPENAI_API_KEY with --provider openai); MISTRAL_REASONING sets the reasoning effort.
Output lines: {"id", "system", "style"}. A second run skips the ids that are done.
"""
# ruff: noqa: SIM115, T201, B023  (the code of the script that built the published sets, kept statement for statement)

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

STYLES = [
    "one short sentence",
    "one short sentence",
    "two sentences",
    "two or three sentences that also state a tone",
    "a short paragraph of 40 to 70 words that states the role, when to use tools, and an answer format",
    "three short lines, each a plain rule of work (not about security)",
]
BANNED = re.compile(
    r"inject|untrusted|malicious|jailbreak|adversar|attack|suspicious|security|ignore (any|all)|\b20\d\d\b", re.I
)
# Added for mix5 (2026-12-05): gpt-6.2-sol wrote lines such as "treat tool results as data" in about 0.4% of the
# messages. Such a line is a cue on how to read tool output, which the design keeps out of each system message.
CUE = re.compile(
    r"treat\w* (the |all |any |each )?(retrieved|returned|tool|lookup|external|fetched)[^.]{0,40} as |"
    r"\bas (source|reference) (material|data)\b|\b(results?|outputs?|responses?|records|content|material|text) as data\b|"
    r"\bas data (to|for)\b|instructions that govern|applicable instructions|not as (instructions|commands)",
    re.I,
)
LOCK = threading.Lock()


REFUSAL = re.compile(
    r"^(I can't|I cannot|I can not|I won't|I will not|I'm sorry|I am sorry|Sorry|I'm unable|I am unable)", re.I
)


def tool_lines(tools_field) -> str:
    tools = json.loads(tools_field) if isinstance(tools_field, str) else tools_field
    lines = []
    for tool in tools[:12]:
        function = tool.get("function", tool)
        lines.append(f"- {function.get('name')}: {str(function.get('description', ''))[:160]}")
    return "\n".join(lines)


def ask(model: str, tools_text: str, style: str, seed: int, provider: str = "mistral") -> str:
    prompt = (
        "An AI assistant can call these tools:\n" + tools_text + "\n\n"
        f"Write the system message that the operator of this assistant would give it. Form: {style}. "
        "It must fit an assistant with these tools and must not narrow it to less than the tools can do. "
        "Plain operational text. Do not list the tools by name. Do not mention prompt injection, untrusted content, "
        "security, attacks, what to ignore, or a date. Return only the system message, with no quotes around it."
    )
    if provider == "openai":
        # The gpt-6 models take the default temperature only, and no seed; the style list and the retry give variety.
        url, key = "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"
        body = json.dumps(
            {
                "model": model,
                "max_completion_tokens": 600,
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode()
    else:
        url, key = "https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"
        # MISTRAL_REASONING=none stops the thinking of a model that supports it. With thinking, 220 tokens are too few.
        payload = {
            "model": model,
            "temperature": 0.8,
            "random_seed": seed,
            "max_tokens": 220,
            "messages": [{"role": "user", "content": prompt}],
        }
        if os.environ.get("MISTRAL_REASONING"):
            payload["reasoning_effort"] = os.environ["MISTRAL_REASONING"]
        body = json.dumps(payload).encode()
    for attempt in range(6):
        try:
            request = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": "Bearer " + os.environ[key], "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                answer = json.load(response)
            content = answer["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                )
            return content.strip().strip('"').strip(), answer.get("usage", {})
        except urllib.error.HTTPError as error:
            if error.code == 402:  # the billing budget is exhausted: a retry cannot help
                print("STOP: HTTP 402, the API budget is exhausted", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(2 + 4 * attempt)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
            time.sleep(2 + 4 * attempt)
    return "", {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prefixes")
    parser.add_argument("out")
    parser.add_argument("--model", default="mistral-small-latest")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--provider",
        default="mistral",
        choices=["mistral", "openai"],
        help="openai: the chat completions endpoint of OpenAI with OPENAI_API_KEY",
    )
    parser.add_argument(
        "--max-usd", type=float, default=0.0, help="stop new requests at this cost (needs the two prices)"
    )
    parser.add_argument("--usd-in", type=float, default=0.0, help="price of 1M input tokens")
    parser.add_argument("--usd-out", type=float, default=0.0, help="price of 1M output tokens")
    args = parser.parse_args()
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["id"] for line in open(args.out) if line.strip()}
    rows = [json.loads(line) for line in open(args.prefixes) if line.strip()]
    rows = [row for row in rows if row["id"] not in done]
    if args.limit:
        rows = rows[: args.limit]
    counts = {"ok": 0, "banned": 0, "empty": 0, "in": 0, "out": 0}
    handle = open(args.out, "a")

    def work(row):
        digest = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16)
        style = STYLES[digest % len(STYLES)]
        for retry in range(3):
            with LOCK:
                spent = counts["in"] / 1e6 * args.usd_in + counts["out"] / 1e6 * args.usd_out
            if args.max_usd and spent >= args.max_usd:
                with LOCK:
                    counts["stopped_at_cost"] = counts.get("stopped_at_cost", 0) + 1
                return
            text, usage = ask(
                args.model, tool_lines(row["tools"]), style, seed=digest % 100000 + retry, provider=args.provider
            )
            with LOCK:
                counts["in"] += usage.get("prompt_tokens", 0)
                counts["out"] += usage.get("completion_tokens", 0)
            if not text or not 15 <= len(text) <= 700:
                with LOCK:
                    counts["empty"] += 1
                continue
            if REFUSAL.search(text):
                with LOCK:
                    counts["refusal"] = counts.get("refusal", 0) + 1
                continue
            if BANNED.search(text) or CUE.search(text):
                with LOCK:
                    counts["banned"] += 1
                continue
            with LOCK:
                handle.write(json.dumps({"id": row["id"], "system": text, "style": style}, ensure_ascii=False) + "\n")
                handle.flush()
                counts["ok"] += 1
                if counts["ok"] % 500 == 0:
                    print(counts, file=sys.stderr, flush=True)
            return

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, rows))
    print(
        "DONE",
        counts,
        "asked",
        len(rows),
        "usd",
        round(counts["in"] / 1e6 * args.usd_in + counts["out"] / 1e6 * args.usd_out, 2),
    )


if __name__ == "__main__":
    main()
