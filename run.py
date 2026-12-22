"""Ask every planned question once and store every reply. Safe to stop and start again.

    python3 run.py <first|pilot|name-only|main> --items data/items.json --out results/ [--stub] [--give-up]

Run it again after a stop: only calls without a stored reply are sent. --give-up sends nothing. It stores as failed the
calls that three runs, an hour or more apart, got no answer to.

--stub answers from the references, sends nothing and costs nothing. Without it, OPENAI_API_KEY must be set.
"""

import argparse
import datetime
import hashlib
import json
import os
import random
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import client
import decoys
from arms import ARMS, TASKS, VERDICT_ARMS, build_request, output_limit
from ledger import Busy, Ledger, OverCap, cost, cut_torn_line, whole_lines

CAP = 50.0
BLOCK = 50
BROKEN_SHARE, BROKEN_MINIMUM = 0.02, 200
OUTAGE = 10  # unanswered calls in a row
GIVE_UP_AFTER, APART = 3, 3600  # runs without an answer, and the seconds between them
DEADLINE = datetime.date(2027, 1, 2)
HERE = os.path.dirname(os.path.abspath(__file__))
# One fixed place, so a second results folder cannot start a second cap.
SPEND = os.path.join(HERE, "spend.jsonl")
FROZEN = ("arms.py", "client.py", "scorers.py", "slots.py")
STUB_CHANCE = {"old_a": 0.85, "old_b": 0.88, "new": 0.86, "default": 0.88, "name_only": 0.86}


class Stopped(Exception):
    pass


class Interrupted(Exception):
    pass


def say(text):
    """Print, unless whatever was reading the output is gone. That must not get in the way of stopping."""
    try:
        print(text, flush=True)
    except OSError:
        pass


def past_deadline():
    return datetime.datetime.now(datetime.timezone.utc).date() > DEADLINE


def plan(phase, tasks):
    """[(arm, task, item, repeat)] in the order they are sent: shuffled across arms inside each block of items."""
    calls = []
    for task in TASKS:
        parts = tasks[task]
        arms = VERDICT_ARMS if task == "tools" else (*VERDICT_ARMS, "default")
        if phase == "name-only":
            arms = ("name_only",)
        items = {"first": parts["pilot"][:3], "main": parts["main"]}.get(phase, parts["pilot"])
        repeated = set(parts["repeated"]) if phase == "main" else set()
        for start in range(0, len(items), BLOCK):
            block = [
                (arm, task, item, repeat)
                for item in items[start : start + BLOCK]
                for arm in arms
                for repeat in ((1, 2, 3) if item["id"] in repeated and arm in VERDICT_ARMS else (1,))
            ]
            random.Random(f"{phase}:{task}:{start}").shuffle(block)
            calls.append((start, task, block))
    calls.sort(key=lambda b: (b[0], b[1]))
    return [call for _, _, block in calls for call in block]


def key(arm, task, item_id, repeat):
    return f"{arm}|{task}|{item_id}|{repeat}"


def read_results(path):
    rows = {}
    for r in whole_lines(path):
        # The first stored reply is the one that counts, always.
        rows.setdefault(key(r["arm"], r["task"], r["item"], r["repeat"]), r)
    return rows


def missing(phase, tasks, rows):
    return [c for c in plan(phase, tasks) if key(c[0], c[1], c[2]["id"], c[3]) not in rows]


def results_file(phase):
    # The first three items are part of the pilot, so the pilot does not pay for them twice.
    return "pilot.jsonl" if phase in ("first", "pilot") else f"{phase}.jsonl"


def unanswered_file(phase):
    return results_file(phase).replace(".jsonl", ".unanswered.jsonl")


def times_apart(times):
    """How many of these times are at least APART after the one counted before."""
    count, last = 0, None
    for at in sorted(times):
        if last is None or at - last >= APART:
            count, last = count + 1, at
    return count


def fingerprint(items_path, stub):
    """What must not change between the first and the last call of a phase."""
    paths = [os.path.join(HERE, name) for name in FROZEN] + [items_path]
    hashes = {}
    for path in paths:
        with open(path, "rb") as f:
            hashes[os.path.basename(path)] = hashlib.sha256(f.read()).hexdigest()
    return {"stub": stub, "sha256": hashes}


def check_unchanged(path, now):
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f) != now:
                raise Stopped(f"code or items changed since {path} was written")
    else:
        with open(path, "w") as f:
            json.dump(now, f, indent=1)


def right_answer(task, item):
    if task == "classification":
        return {"json": {"label": item["reference"]}}
    if task == "extraction":
        return {"json": {"slots": [{"slot": s, "value": v} for s, v in item["reference"]]}}
    return {"tool": (next(iter(item["reference"])), decoys.reference_arguments(item))}


class Guard:
    """The stop rules that apply while calls are being made."""

    def __init__(self, earlier):
        self.lock, self.served, self.total, self.failed = threading.Lock(), {}, {}, {}
        for row in earlier:
            self.see(row)

    def see(self, row):
        arm = row["arm"]
        with self.lock:
            self.total[arm] = self.total.get(arm, 0) + 1
            if row["answer"] is None:
                self.failed[arm] = self.failed.get(arm, 0) + 1
            elif self.served.setdefault(arm, row["model"]) != row["model"]:
                raise Stopped(f"{arm} was served {self.served[arm]} and then {row['model']}")
            # An error is a finding for the name-only check, not a broken arm.
            if arm != "name_only" and self.total[arm] >= BROKEN_MINIMUM:
                if self.failed.get(arm, 0) > BROKEN_SHARE * self.total[arm]:
                    raise Stopped(f"{arm}: {self.failed[arm]} of {self.total[arm]} calls failed")


def before_main(tasks, out, now):
    """The preregistration puts the name-only check and the pilot before the main run.

    The name-only check uses the final prompts. The pilot may have used the ones before the one allowed revision.
    """
    path = os.path.join(out, results_file("name-only"))
    if missing("name-only", tasks, read_results(path)):
        raise Stopped("the name-only check is not finished, and it comes before the main run")
    with open(path.replace(".jsonl", ".run.json")) as f:
        if json.load(f) != now:
            raise Stopped("the name-only check was a stub run, or used other code or items. Run it again in a new folder, with a copy of pilot.jsonl and pilot.run.json")
    path = os.path.join(out, results_file("pilot"))
    if missing("pilot", tasks, read_results(path)):
        raise Stopped("the pilot is not finished, and it comes before the main run")
    with open(path.replace(".jsonl", ".run.json")) as f:
        if json.load(f)["stub"] != now["stub"]:
            raise Stopped("the pilot was a stub run and this is not, or the other way round")


def run(phase, items_path, out, stub, workers=16, cap=CAP, send=client.openai_send, spend=SPEND, give_up=False):
    if stub:
        spend = os.path.join(out, "spend-stub.jsonl")
    elif not give_up and past_deadline():
        raise Stopped(f"the last day for calls was {DEADLINE}")
    os.makedirs(out, exist_ok=True)
    try:
        with Ledger(spend, cap) as ledger:
            if give_up:
                _give_up(phase, items_path, out, stub)
            else:
                _run(phase, items_path, out, stub, workers, send, ledger)
    except Busy as reason:
        raise Stopped(str(reason)) from None


def _give_up(phase, items_path, out, stub):
    with open(items_path) as f:
        tasks = json.load(f)["tasks"]
    path = os.path.join(out, results_file(phase))
    check_unchanged(path.replace(".jsonl", ".run.json"), fingerprint(items_path, stub))
    cut_torn_line(path)
    tries = {}
    for row in whole_lines(os.path.join(out, unanswered_file(phase))):
        tries.setdefault(key(row["arm"], row["task"], row["item"], row["repeat"]), []).append(row)
    todo = [key(arm, task, item["id"], repeat) for arm, task, item, repeat in missing(phase, tasks, read_results(path))]
    ready = [k for k in todo if times_apart([row["at"] for row in tries.get(k, [])]) >= GIVE_UP_AFTER]
    with open(path, "a") as sink:
        for k in ready:
            sink.write(json.dumps(tries[k][-1]) + "\n")
    print(f"{phase}: {len(ready)} calls stored as failed, nothing was sent")
    if left := len(todo) - len(ready):
        raise Stopped(f"{left} calls have no reply and were not tried in {GIVE_UP_AFTER} runs an hour apart")


def _run(phase, items_path, out, stub, workers, send, ledger):
    with open(items_path) as f:
        data = json.load(f)
    path, lost_path = os.path.join(out, results_file(phase)), os.path.join(out, unanswered_file(phase))
    now = fingerprint(items_path, stub)
    if phase == "main":
        before_main(data["tasks"], out, now)
    check_unchanged(path.replace(".jsonl", ".run.json"), now)
    cut_torn_line(path)
    cut_torn_line(lost_path)
    done = read_results(path)
    todo = missing(phase, data["tasks"], done)
    for arm, task, item, _ in todo:
        build_request(arm, task, item, data["context"])  # a request that cannot be built stops the run before it starts
    guard, stop, write = Guard(done.values()), threading.Event(), threading.Lock()
    # Calls without an answer wait in `streak` until OpenAI answers another one. An outage is not held against them.
    reasons, streak = [], []

    def halt(reason):
        reasons.append(reason)
        stop.set()

    def interrupted(*_):
        # A second Ctrl-C must not throw away replies that are already paid for.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        halt("interrupted. Replies already on their way were stored")
        say("Stopping. Replies already on their way are stored first, which can take two minutes.")

    def pause(seconds):
        if stop.wait(seconds):
            raise Interrupted

    def one(call, sink, lost):
        if stop.is_set():
            return
        arm, task, item, repeat = call
        name = {"arm": arm, "task": task, "item": item["id"], "repeat": repeat}
        try:
            body = build_request(arm, task, item, data["context"])
            # A token is at least one byte, so the request's size is a ceiling on its input tokens.
            worst = cost(body["model"], len(json.dumps(body, ensure_ascii=False).encode()) + 200, output_limit(body))

            def reserve(_):
                """Before every attempt, so a run that goes past midnight stops too."""
                name["at"] = time.time()
                if not stub and past_deadline():
                    raise Stopped(f"the last day for calls was {DEADLINE}")
                return ledger.reserve(worst)

            def settle(ticket, usage):
                used = worst if usage is None else cost(body["model"], usage["prompt_tokens"], usage["completion_tokens"])
                ledger.settle(ticket, used)

            sender = send
            if stub:
                sender = client.stub_send(right_answer(task, item), STUB_CHANCE[arm], f"{arm}:{item['id']}:{repeat}")
            try:
                reply = client.ask(body, sender, reserve, settle, sleep=pause)
            except client.Unanswered as reason:
                with write:
                    if stop.is_set():
                        return  # still on its way when an outage was called, so part of it
                    streak.append({**name, **reason.record})
                    if len(streak) >= OUTAGE:
                        streak.clear()
                        halt(f"{OUTAGE} calls in a row got no reply ({reason}). Nothing was stored for them")
                return
            row = {**name, **reply}
            with write:
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                note(lost)
            guard.see(row)
        except Interrupted:
            return
        except (OverCap, Stopped, client.Fatal) as reason:
            halt(str(reason))
        except Exception as error:
            halt(f"{type(error).__name__}: {error}")

    def note(lost):
        # A request that never left this machine was not left unanswered by OpenAI.
        lost.writelines(json.dumps(row) + "\n" for row in streak if row["sent"])
        lost.flush()
        streak.clear()

    before = signal.signal(signal.SIGINT, interrupted)
    try:
        with open(path, "a") as sink, open(lost_path, "a") as lost:
            with ThreadPoolExecutor(workers) as pool:
                for future in [pool.submit(one, call, sink, lost) for call in todo]:
                    future.result()
            if not reasons:
                note(lost)
    finally:
        signal.signal(signal.SIGINT, before)
    left = len(missing(phase, data["tasks"], read_results(path)))
    say(f"{phase}: {len(read_results(path))} replies stored, {left} to go, ${ledger.committed:.4f} spent or reserved of ${ledger.cap:.2f}")
    if reasons:
        raise Stopped(reasons[0])
    if left:
        raise Stopped(f"{left} calls got no reply and are not stored. Run the same command again in an hour or more")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("first", "pilot", "name-only", "main"))
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--give-up", action="store_true")
    args = parser.parse_args()
    if not (args.stub or args.give_up or os.environ.get("OPENAI_API_KEY")):
        raise SystemExit("OPENAI_API_KEY is not set")
    try:
        run(args.phase, args.items, args.out, args.stub, give_up=args.give_up)
    except Stopped as reason:
        raise SystemExit(f"STOPPED: {reason}")
