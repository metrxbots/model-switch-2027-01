"""A spend ledger with a hard cap. Every call reserves its worst case before it is sent."""

import fcntl
import json
import os
import threading

# Dollars per million tokens (input, output), from OpenAI's model pages, 2026-12-22.
PRICES = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "gpt-4.1-mini-2025-04-14": (0.40, 1.60),
    "gpt-6-luna": (0.10, 0.50),
}
# Dollars per million input tokens (read from the cache, written to it), same source. OpenAI caches long prompts by
# itself. Only gpt-6-luna is charged more for a write than for plain input.
CACHE_PRICES = {
    "gpt-4o-mini-2024-07-18": (0.075, 0.15),
    "gpt-4.1-mini-2025-04-14": (0.10, 0.40),
    "gpt-6-luna": (0.01, 0.125),
}


class OverCap(Exception):
    pass


class Busy(Exception):
    pass


def whole_lines(path):
    """The JSON lines of a file. A last line without its newline was cut off mid-write and is not returned."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        *lines, _ = f.read().split(b"\n")
    return [json.loads(line) for line in lines if line.strip()]


def cut_torn_line(path):
    """Remove a last line that was cut off mid-write, so the next one does not run into it."""
    if os.path.exists(path):
        with open(path, "rb+") as f:
            f.truncate(f.read().rfind(b"\n") + 1)


def list_cost(model, tokens_in, tokens_out):
    """Every token at the standard price, as if nothing were cached."""
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def cost(model, tokens_in, tokens_out):
    """The most a call can cost, used for the cap: every input token at the dearest input price."""
    price_in, price_out = PRICES[model]
    price_in = max(price_in, *CACHE_PRICES.get(model, (0, 0)))
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def billed(model, usage):
    """What OpenAI charges for a call, from its own token counts. Cached and written tokens are part of prompt_tokens."""
    details = usage.get("prompt_tokens_details") or {}
    cached, written = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
    price_cached, price_written = CACHE_PRICES[model]
    plain = list_cost(model, usage["prompt_tokens"] - cached - written, usage["completion_tokens"])
    return plain + (cached * price_cached + written * price_written) / 1e6


def committed_in(path):
    """What a ledger file has spent or reserved, without locking it."""
    open_, spent = {}, 0.0
    for event in whole_lines(path):
        if event["event"] == "reserve":
            open_[event["id"]] = event["usd"]
        else:
            open_.pop(event["id"])
            spent += event["usd"]
    return spent + sum(open_.values())


class Ledger:
    """Appends one line per event. A call with no recorded end keeps its full reservation, also after a restart.

    The file is locked while it is open, so two runs cannot each spend up to the cap. Dropping a torn last line is safe:
    a torn reservation was never sent, and a torn settlement leaves the full reservation in place.
    """

    def __init__(self, path, cap):
        self.cap, self.lock, self.open, self.spent, self.count = cap, threading.Lock(), {}, 0.0, 0
        self.file = open(path, "a")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise Busy(f"another run is using {path}") from None
        cut_torn_line(path)
        for event in whole_lines(path):
            self._apply(event)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def _apply(self, event):
        if event["event"] == "reserve":
            self.open[event["id"]] = event["usd"]
            self.count = max(self.count, event["id"])
        else:
            self.open.pop(event["id"])
            self.spent += event["usd"]

    def _write(self, event):
        self.file.write(json.dumps(event) + "\n")
        self.file.flush()
        self._apply(event)

    @property
    def committed(self):
        return self.spent + sum(self.open.values())

    def reserve(self, usd):
        with self.lock:
            if self.committed + usd > self.cap:
                raise OverCap(f"${self.committed:.4f} committed plus ${usd:.4f} is over the ${self.cap:.2f} cap")
            self._write({"event": "reserve", "id": self.count + 1, "usd": usd})
            return self.count

    def settle(self, reservation, usd):
        with self.lock:
            self._write({"event": "settle", "id": reservation, "usd": usd})
