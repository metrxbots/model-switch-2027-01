"""Save what your current model answers today, before it is shut down.

    python3 save_baseline.py requests.jsonl baseline.jsonl --cap 5

Each line of requests.jsonl is one Chat Completions request body, as your app sends it, with `stream` and `n` removed and
`max_completion_tokens` set above your longest real reply. OpenAI's whole reply is stored beside its line number. Requests
go out one at a time, at OpenAI's standard price (`service_tier: "default"`). To ask again and see how much the old model
varies, use a new output file: each file has its own cap.

After January 14, 2027 OpenAI's API no longer answers for gpt-4o-mini or gpt-4.1-mini, or for your fine-tunes of them.
Needs OPENAI_API_KEY and Python 3.9 or later. Spending stops at --cap dollars. Any other model needs its price:

    --price ft:gpt-4o-mini-2024-07-18:acme::abc123 0.30 1.20

If OpenAI charges that model more for cache writes than for input, give the cache-write price as the input price.
"""

import argparse
import functools
import json
import os

import client
from ledger import PRICES, Busy, Ledger, OverCap, cost, cut_torn_line, whole_lines

TIMEOUT = 900  # seconds. A long reply is not sent until it is finished
UNANSWERED = 3  # in a row, then stop
SEND = functools.partial(client.openai_send, timeout=TIMEOUT)

# The short names point at the dated ones, at the same price.
PRICES.update({"gpt-4o-mini": PRICES["gpt-4o-mini-2024-07-18"], "gpt-4.1-mini": PRICES["gpt-4.1-mini-2025-04-14"]})


def fault(body):
    """Why this script cannot send a request within a cap, or None."""
    if body.get("model") not in PRICES:
        return f"add --price {body.get('model')} and its dollars per million input and output tokens"
    if not (body.get("max_completion_tokens") or body.get("max_tokens")):
        return "set max_completion_tokens above your longest real reply, so the cost has a ceiling"
    if body.get("stream") or body.get("n", 1) != 1:
        return "remove stream and n, this script reads one whole reply"
    if "service_tier" in body or "web_search_options" in body:
        return "remove service_tier and web_search_options, their price is not in the cap"
    for message in body.get("messages", []):
        if isinstance(message.get("content"), list) and any(p.get("type") != "text" for p in message["content"]):
            return "it has an image, audio or a file, and this script can only cap the cost of text"
    return None


def save(requests_path, out, cap, send=SEND):
    with open(requests_path) as f:
        bodies = [json.loads(line) for line in f if line.strip()]
    for number, body in enumerate(bodies, 1):
        if why := fault(body):
            raise SystemExit(f"line {number}: {why}")
    failed = in_a_row = 0
    with Ledger(out + ".spend", cap) as ledger, open(out, "a") as sink:
        cut_torn_line(out)
        done = {row["line"]: row["request"] for row in whole_lines(out)}
        for number, body in enumerate(bodies, 1):
            if number in done:
                if done[number] != body:
                    raise SystemExit(f"line {number} is not the request already saved in {out}. Use a new output file")
                continue
            sent = {**body, "service_tier": "default"}
            limit = body.get("max_completion_tokens") or body["max_tokens"]
            worst = cost(body["model"], len(json.dumps(sent, ensure_ascii=False).encode("utf-8", "surrogatepass")) + 200, limit)

            def reserve(_, worst=worst):
                return ledger.reserve(worst)

            def settle(ticket, usage, model=body["model"], worst=worst):
                used = worst if usage is None else cost(model, usage["prompt_tokens"], usage["completion_tokens"])
                ledger.settle(ticket, used)

            try:
                row, in_a_row = client.ask(sent, send, reserve, settle, keep_reply=True, repeat_lost=False), 0
            except client.Unanswered as reason:
                row, in_a_row = reason.record, in_a_row + 1
            # A reply in a shape this script does not know was still paid for, so it is saved too.
            if row["status"] != 200:
                failed += 1
                print(f"line {number}: status {row['status']} {row['error']}. Not saved, run again to retry.")
                if in_a_row == UNANSWERED:
                    raise client.Fatal(f"{UNANSWERED} requests in a row got no reply. Check your connection and run again")
                continue
            if row.get("finish_reason") == "length":
                print(f"line {number}: the reply was cut off by your token limit. Raise it and use a new output file.")
            sink.write(json.dumps({"line": number, "request": body, **row}) + "\n")
            sink.flush()
        print(f"{len(bodies) - failed} of {len(bodies)} replies saved in {out}, ${ledger.spent:.4f} spent")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("requests")
    parser.add_argument("out")
    parser.add_argument("--cap", type=float, default=5.0)
    parser.add_argument("--price", nargs=3, action="append", default=[], metavar=("MODEL", "INPUT", "OUTPUT"))
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    PRICES.update({model: (float(price_in), float(price_out)) for model, price_in, price_out in args.price})
    try:
        raise SystemExit(bool(save(args.requests, args.out, args.cap)))
    except (Busy, OverCap, client.Fatal) as reason:
        raise SystemExit(f"STOPPED: {reason}")
