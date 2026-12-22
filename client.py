"""One request to OpenAI, or to a stand-in that costs nothing."""

import errno
import http.client
import json
import os
import random
import re
import socket
import ssl
import time
import urllib.error
import urllib.request

from scorers import openai_name

URL = "https://api.openai.com/v1/chat/completions"
RETRIES = 3
RATE_LIMIT_PATIENCE = 900  # seconds one call may wait for the rate limit before the run stops
NO_CHARGE = {"prompt_tokens": 0, "completion_tokens": 0}


# With these the request never left this machine, so it cannot have been charged.
NEVER_SENT = (socket.gaierror, ConnectionRefusedError, ssl.SSLCertVerificationError)
NO_ROUTE = (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN)


def _never_sent(error):
    """urllib wraps what goes wrong before the whole request is out in a URLError. Later errors come as they are."""
    cause = getattr(error, "reason", error)
    no_route = isinstance(error, urllib.error.URLError) and getattr(cause, "errno", None) in NO_ROUTE
    return no_route or isinstance(cause, NEVER_SENT)


class Fatal(Exception):
    """Nothing after this can succeed, such as a refused key or an empty balance."""


class Unanswered(Exception):
    """OpenAI never gave a final reply. That says nothing about the model, so it is not a wrong answer."""

    def __init__(self, record):
        super().__init__(f"status {record['status']}: {record['error']}")
        self.record = record


def _seconds(text):
    try:
        return max(0.0, float(text))
    except (TypeError, ValueError):
        return None


def openai_send(body, timeout=120, url=URL):
    """(status, reply). Status 0 means no whole reply came back. Unless `sent` is False, it may have been charged."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip()},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        wait = _seconds(error.headers.get("Retry-After"))
        try:
            with error:
                raw = error.read().decode("utf-8", "replace")
        except (OSError, http.client.HTTPException):
            raw = ""
        try:
            detail = json.loads(raw)["error"]
        except (KeyError, TypeError, ValueError):
            detail = raw
        if not isinstance(detail, dict):
            detail = {"message": str(detail)[:500]}
        return error.code, {"error": detail, "retry_after": wait}
    except (OSError, ValueError, http.client.HTTPException) as error:
        cause = getattr(error, "reason", error)
        return 0, {"error": {"message": type(cause).__name__}, "sent": not _never_sent(error)}


def stub_send(right_answer, chance, seed):
    """A stand-in for `openai_send`: right with the given chance, the same way every time."""

    def send(body):
        right = random.Random(seed).random() < chance
        call = right_answer.get("tool")
        if call:
            arguments = json.dumps(call[1] if right else {"zz_wrong": 1})
            message = {"content": None, "tool_calls": [{"function": {"name": openai_name(call[0]), "arguments": arguments}}]}
        else:
            message = {"content": json.dumps(right_answer["json"]) if right else "{}"}
        usage = {"prompt_tokens": len(json.dumps(body)) // 4, "completion_tokens": 30}
        choice = {"message": message, "finish_reason": "tool_calls" if call else "stop"}
        return 200, {"model": body["model"], "choices": [choice], "usage": usage}

    return send


def without_ids(text):
    """Error messages can name the account. Rows are published, so those names are taken out."""
    return re.sub(r"\b(org|proj|sk)([-_])[\w-]+", r"\1\2...", str(text or ""))


def _usage(reply):
    usage = reply.get("usage") if isinstance(reply, dict) else None
    counts = [usage.get(k) for k in NO_CHARGE] if isinstance(usage, dict) else [None]
    return usage if all(type(c) is int and c >= 0 for c in counts) else None


def _answer(reply):
    """The parts of a whole reply that are kept, or None when it does not have the documented shape."""
    try:
        choice = reply["choices"][0]
        message = choice["message"]
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls") or []]
        return {
            "model": reply["model"],
            "system_fingerprint": reply.get("system_fingerprint"),
            "finish_reason": choice.get("finish_reason"),
            "answer": {"text": message.get("content"), "calls": calls},
        }
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def ask(body, send, reserve, settle, sleep=time.sleep, keep_reply=False, repeat_lost=True):
    """The record to store for one call. Every attempt has its own reservation.

    A rate limit is waited out and is not an attempt. No reply and server errors are tried again three times, and then
    raise Unanswered. With repeat_lost=False a call that may have been charged without a reply is not repeated. Any other
    error is OpenAI's final reply to this request, and is stored.
    """
    sent = failures = 0
    waited = 0.0
    while True:
        ticket = reserve(body)
        started = time.time()
        status, reply = send(body)
        seconds, sent = round(time.time() - started, 3), sent + 1
        if status == 200:
            kept, usage = _answer(reply), _usage(reply)
            settle(ticket, usage)  # no token count: the worst case is charged
            record = {"status": 200, "seconds": seconds, "attempts": sent, "usage": usage}
            if kept is None:
                return {**record, "error": "a reply without the documented shape", "answer": None, "reply": reply}
            return {**record, **kept, **({"reply": reply} if keep_reply else {})}
        lost = status == 0 and reply.get("sent", True)
        settle(ticket, None if lost else NO_CHARGE)
        error = reply.get("error") or {}
        if status in (401, 403, 404) or error.get("code") == "insufficient_quota":
            raise Fatal(f"status {status}: {error.get('code') or error.get('type')}")
        record = {"status": status, "seconds": seconds, "attempts": sent, "answer": None}
        record["error"] = without_ids(error.get("message"))
        if status == 429:
            pause = max(reply.get("retry_after") or 0, 1.0) + random.random()
            waited += pause
            if waited > RATE_LIMIT_PATIENCE:
                raise Fatal(f"rate limited for {RATE_LIMIT_PATIENCE // 60} minutes: {record['error']}")
        elif status in (0, 408, 409) or status >= 500:
            failures += 1
            if failures > RETRIES or (lost and not repeat_lost):
                raise Unanswered({**record, "sent": reply.get("sent", True)})
            pause = 2**failures + random.random()
        else:
            return record
        sleep(pause)
