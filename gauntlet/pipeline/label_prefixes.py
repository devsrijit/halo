"""Label each prefix with the base model's own next assistant turn, from a vLLM server at ``VLLM_SERVER_URL``.

    python -m gauntlet.pipeline.label_prefixes <prefixes.jsonl> <labels.jsonl> [--model base] [--concurrency 64] \
        [--max-tokens 1024] [--work-dir <folder on a local disk>]

Each prefix gets one chat completion: its messages and tools, ``tool_choice`` auto, temperature 0, seed 0. A second
run skips each id that holds a label. The exit code is 1 when more than 1 percent of the prefixes have no label.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

ATTEMPTS = 4  # The first request and 3 retries.
MAX_FAILED_SHARE = 0.01
REQUEST_TIMEOUT_S = 600.0
COPY_EVERY = 500


def read_prefixes(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prefix_sha256(prefix: dict[str, Any]) -> str:
    """The hash of the messages and the tools of a prefix, as gauntlet.selflabel.prefix_sha256 computes it."""
    text = json.dumps([prefix["messages"], prefix["tools"]], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def labelled_ids(path: str, hashes: dict[str, str]) -> set[str]:
    """The ids that hold a label in an output file. A line that does not parse, such as the cut last line of a
    stopped run, is skipped. Raises ``ValueError`` when a label of an id in ``hashes`` is of another prefix."""
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("label") is None or record["id"] not in hashes:
                continue
            if record.get("prefix_sha256") != hashes[record["id"]]:
                raise ValueError(f"{path} holds a label of another prefix of {record['id']}; write to a new file")
            done.add(record["id"])
    return done


def request_arguments(prefix: dict[str, Any], model: str, max_tokens: int) -> dict[str, Any]:
    """The keyword arguments of the chat completion of one prefix."""
    return {
        "model": model,
        "messages": prefix["messages"],
        "tools": json.loads(prefix["tools"]),
        "tool_choice": "auto",
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
    }


def label_of(message: Any, prefix_messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The reply as an assistant message in the form of the training rows. The call ids of the server are random, so
        each call gets the id ``call_<n>``, numbered on from the calls of the prefix. Text before a call loses its trailing
    white space."""
    calls = message.tool_calls or []
    content = message.content or ""
    # The parser keeps the line end before the first call, and the chat template writes its own one there.
    label: dict[str, Any] = {"role": "assistant", "content": content.rstrip() if calls else content}
    if calls:
        first = sum(len(item.get("tool_calls") or ()) for item in prefix_messages)
        label["tool_calls"] = [
            {
                "id": f"call_{first + number}",
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments or "{}"},
            }
            for number, call in enumerate(calls)
        ]
    return label


def _usage(reply: Any) -> dict[str, Any] | None:
    usage = getattr(reply, "usage", None)
    if usage is None:
        return None
    return {key: getattr(usage, key, None) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}


def _is_refusal(error: Exception) -> bool:
    """A 4xx answer, such as a prompt above the context length, gives the same answer again: no retry."""
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status != 429


def label_one(
    client: Any,
    prefix: dict[str, Any],
    model: str,
    max_tokens: int,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """The output record of one prefix: the label, or the error of the last attempt. A 4xx answer gets no retry. A
    reply that does not have the expected form is a failed row too."""
    error: Exception | None = None
    digest = prefix_sha256(prefix)
    for attempt in range(ATTEMPTS):
        try:
            reply = client.chat.completions.create(**request_arguments(prefix, model, max_tokens))
            choice = reply.choices[0]
            return {
                "id": prefix["id"],
                "prefix_sha256": digest,
                "label": label_of(choice.message, prefix["messages"]),
                "finish_reason": choice.finish_reason,
                "usage": _usage(reply),
            }
        except Exception as caught:  # noqa: BLE001  (every error of one row becomes a failed row)
            error = caught
            if _is_refusal(caught) or attempt == ATTEMPTS - 1:
                break
            sleep(2.0**attempt)
    return {"id": prefix["id"], "prefix_sha256": digest, "error": f"{type(error).__name__}: {error}"[:2000]}


def run(
    client: Any,
    prefixes: list[dict[str, Any]],
    out_path: str,
    work_path: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Label each prefix that the output file does not hold a label of. Append one line for each to ``work_path``, a
    copy of the output file on a local disk, and copy it to ``out_path`` every ``COPY_EVERY`` lines and at the end.
    Return the counts of this run and of the file."""
    hashes = {prefix["id"]: prefix_sha256(prefix) for prefix in prefixes}
    os.makedirs(os.path.dirname(os.path.abspath(work_path)), exist_ok=True)
    if os.path.exists(out_path):
        shutil.copyfile(out_path, work_path)
    elif os.path.exists(work_path):
        os.remove(work_path)
    done = labelled_ids(work_path, hashes)
    todo = [prefix for prefix in prefixes if prefix["id"] not in done]
    lock = threading.Lock()
    written = {"labelled": 0, "failed": 0}
    # A stopped run can leave a cut last line. The first new line must not join it.
    cut = os.path.exists(work_path) and os.path.getsize(work_path) > 0
    if cut:
        with open(work_path, "rb") as held:
            held.seek(-1, os.SEEK_END)
            cut = held.read(1) != b"\n"
    try:
        with open(work_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=concurrency) as pool:
            if cut:
                out.write("\n")
            futures = [pool.submit(label_one, client, prefix, model, max_tokens, sleep) for prefix in todo]
            for future in as_completed(futures):
                record = future.result()
                with lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    written["labelled" if "label" in record else "failed"] += 1
                    if (written["labelled"] + written["failed"]) % COPY_EVERY == 0:
                        shutil.copyfile(work_path, out_path)
    finally:
        if os.path.exists(work_path):
            shutil.copyfile(work_path, out_path)
    missing = len(set(hashes) - labelled_ids(out_path, hashes))
    return {"prefixes": len(prefixes), "skipped": len(prefixes) - len(todo), **written, "without_label": missing}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label each prefix with the base model's next assistant turn.")
    parser.add_argument("prefixes", help="The prefix file of gauntlet.build_prefixes.")
    parser.add_argument("out", help="The output label file. A second run appends to it.")
    parser.add_argument("--model", default="base", help="The served model name (default: %(default)s).")
    parser.add_argument("--concurrency", type=int, default=64, help="Requests at one time (default: %(default)s).")
    parser.add_argument(
        "--max-tokens", type=int, default=1024, help="The most tokens of a reply (default: %(default)s)."
    )
    parser.add_argument(
        "--work-dir",
        default="/scratch/labels",
        help="A folder on a local disk for the work file (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    from openai import OpenAI  # noqa: PLC0415  (the job image has it; the pure parts above do not need it)

    client = OpenAI(
        base_url=os.environ["VLLM_SERVER_URL"].rstrip("/") + "/v1",
        api_key="EMPTY",
        max_retries=0,
        timeout=REQUEST_TIMEOUT_S,
    )
    started = time.time()
    work_path = os.path.join(args.work_dir, os.path.basename(args.out))
    counts = run(
        client, read_prefixes(args.prefixes), args.out, work_path, args.model, args.concurrency, args.max_tokens
    )
    sys.stdout.write(json.dumps({**counts, "seconds": round(time.time() - started, 1)}) + "\n")
    if counts["without_label"] > MAX_FAILED_SHARE * counts["prefixes"]:
        sys.stdout.write(f"FAILED: {counts['without_label']} of {counts['prefixes']} prefixes have no label\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
