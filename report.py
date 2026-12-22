"""Read stored replies and print the preregistered tables.

    python3 report.py projection --items data/items.json --out results/   # after the pilot
    python3 report.py name-only  --items data/items.json --out results/
    python3 report.py main       --items data/items.json --out results/   # refuses until every reply is stored
"""

import argparse
import collections
import json
import os
import statistics

from arms import ARMS, TASKS, VERDICT_ARMS
from ledger import billed, committed_in, cost, list_cost
from run import SPEND, fingerprint, key, missing, plan, read_results, results_file
from scorers import parse_object, reference_pairs, score, slot_pairs
from stats import compare, heterogeneity, planning_row

ASK_ABOVE = 25.0


def load(phase, items_path, out):
    with open(items_path) as f:
        data = json.load(f)
    path = os.path.join(out, results_file(phase))
    rows = read_results(path)
    with open(path.replace(".jsonl", ".run.json")) as f:
        stored = json.load(f)
    if stored["stub"]:
        print("STUB RUN: no model was called. These numbers mean nothing.\n")
    now = fingerprint(items_path, stored["stub"])["sha256"]
    for name in ("scorers.py", os.path.basename(items_path)):
        if stored["sha256"].get(name) != now[name]:
            raise SystemExit(f"{name} is not the file these replies were collected with. No pass rates are computed.")
    if absent := missing(phase, data["tasks"], rows):
        raise SystemExit(f"{len(absent)} planned replies are not stored. No pass rates are computed.")
    return data["tasks"], rows, stored["stub"]


def dollars(row, rule):
    usage = row.get("usage")
    return rule(ARMS[row["arm"]][0], usage["prompt_tokens"], usage["completion_tokens"]) if usage else 0.0


def charged(row):
    return billed(ARMS[row["arm"]][0], row["usage"]) if row.get("usage") else 0.0


def passes(rows, arm, task, items, repeat=1):
    return {i["id"]: score(task, rows[key(arm, task, i["id"], repeat)]["answer"], i) for i in items}


def refused(rows, task, items):
    """Ids OpenAI refused with a 400 from every verdict arm. No model answered them, so they are in no comparison."""
    return {i["id"] for i in items if all(rows[key(a, task, i["id"], 1)]["status"] == 400 for a in VERDICT_ARMS)}


def projection(items_path, out):
    tasks, rows, stub = load("pilot", items_path, out)
    planned = collections.Counter((arm, task) for arm, task, _, _ in plan("main", tasks))
    total = 0.0
    print("Every input token is counted at the model's dearest input price, so the bill can only be lower.")
    print("arm      task            pilot $/call  main calls  projected $")
    for (arm, task), calls in planned.items():
        mean = statistics.mean(dollars(r, cost) for r in rows.values() if (r["arm"], r["task"]) == (arm, task))
        total += mean * calls
        print(f"{arm:8} {task:15} {mean:.6f}      {calls:6}      {mean * calls:.2f}")
    so_far = committed_in(os.path.join(out, "spend-stub.jsonl") if stub else SPEND)
    print(f"\nPROJECTED MAIN RUN: ${total:.2f}, and ${so_far:.2f} spent or reserved so far")
    print(f"TOTAL ${total + so_far:.2f}: {'STOP AND ASK THE OWNER' if total + so_far > ASK_ABOVE else 'under'} the ${ASK_ABOVE:.0f} line")
    print("\nFormat faults in the pilot (a reply no scorer could read):")
    for arm, task in planned:
        faults = sum(unreadable(r) for r in rows.values() if (r["arm"], r["task"]) == (arm, task))
        print(f"{arm:8} {task:15} {faults}")
    print("\nPlanning table. Only the share of items where the two models disagree is taken from the pilot.")
    print("comparison  task            items  disagree  half-width  clears -3 at 0  at -1")
    for old in ("old_a", "old_b"):
        for task in TASKS:
            pilot, n = tasks[task]["pilot"], len(tasks[task]["main"])
            a, b = passes(rows, old, task, pilot), passes(rows, "new", task, pilot)
            share = sum(a[i] != b[i] for i in a) / len(a)
            p = planning_row(n, share)
            print(
                f"new-{old}   {task:15} {n:5}  {share:7.0%}  {100 * p['half_width']:9.1f}  "
                f"{p['chance_at_0']:13.0%}  {p['chance_at_minus_1']:5.0%}"
            )


def unreadable(row):
    answer = row["answer"]
    if answer is None:
        return True
    if row["task"] == "tools":
        return not answer["calls"] or any(parse_object(text) is None for _, text in answer["calls"])
    return parse_object(answer["text"]) is None


def name_only(items_path, out):
    _, rows, _ = load("name-only", items_path, out)
    for task in TASKS:
        mine = [r for r in rows.values() if r["task"] == task]
        print(f"\n{task}: {len(mine)} calls")
        for (status, error), count in collections.Counter((r["status"], r.get("error")) for r in mine).most_common():
            print(f"  {count} x status {status} {error or ''}")
        good = [r for r in mine if r["answer"]]
        if good:
            tokens = statistics.median((r["usage"] or {}).get("completion_tokens", 0) for r in good)
            print(f"  median output tokens {tokens:.0f}, median time {statistics.median(r['seconds'] for r in good):.2f} s")
            print(f"  cut off by the token limit: {sum(r['finish_reason'] == 'length' for r in good)}")


def slot_f1(rows, arm, items):
    hit = said = wanted = 0
    for item in items:
        answer = rows[key(arm, "extraction", item["id"], 1)]["answer"]
        got, want = (slot_pairs(answer["text"]) if answer else None) or set(), reference_pairs(item["reference"])
        hit, said, wanted = hit + len(got & want), said + len(got), wanted + len(want)
    return 2 * hit / (said + wanted) if said + wanted else 1.0


def percentile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, int(share * len(values)))]


def main_report(items_path, out):
    tasks, rows, _ = load("main", items_path, out)
    print("Verdicts: new minus old, in points, first answer to each item, 99.17% interval\n")
    print("| Compared with | Task | Items | Old | New | Difference | Interval | Verdict |")
    print("|---|---|---|---|---|---|---|---|")
    changed = []
    left_out = {}
    for task in TASKS:
        left_out[task] = refused(rows, task, tasks[task]["main"])
        tasks[task]["main"] = [i for i in tasks[task]["main"] if i["id"] not in left_out[task]]
    for old in ("old_a", "old_b"):
        results = []
        for task in TASKS:
            items = tasks[task]["main"]
            r = compare(passes(rows, old, task, items), passes(rows, "new", task, items))
            results.append(r)
            print(
                f"| {ARMS[old][0]} | {task} | {r['n']} | {r['old_rate']:.1%} | {r['new_rate']:.1%} | "
                f"{100 * r['difference']:+.1f} | {100 * r['low']:+.1f} to {100 * r['high']:+.1f} | {r['verdict']} |"
            )
            answered = [i for i in items if all(rows[key(a, task, i["id"], 1)]["answer"] for a in (old, "new"))]
            again = compare(passes(rows, old, task, answered), passes(rows, "new", task, answered))
            if again["verdict"] != r["verdict"]:
                changed.append(f"{old} {task}: without failed calls the verdict is `{again['verdict']}`, n={again['n']}")
        print(f"\nDoes it depend on the task, against {ARMS[old][0]}? {heterogeneity(results)}\n")
    for task, ids in left_out.items():
        if ids:
            print(f"Left out of every number, OpenAI refused the request for all three models: {task} {sorted(ids)}")
    print("Failed calls " + ("change a verdict:\n" + "\n".join(changed) if changed else "do not change any verdict."))

    print("\nRun-to-run noise, 500 items per task asked three times in each arm")
    votes = {}
    for task in TASKS:
        repeated = [i for i in tasks[task]["main"] if i["id"] in set(tasks[task]["repeated"])]
        for arm in VERDICT_ARMS:
            three = [passes(rows, arm, task, repeated, n) for n in (1, 2, 3)]
            unsteady = sum(len({t[i["id"]] for t in three}) > 1 for i in repeated)
            votes[arm, task] = {i["id"]: sum(t[i["id"]] for t in three) >= 2 for i in repeated}
            print(f"  {arm:6} {task:15} pass or fail changed between answers on {unsteady} of {len(repeated)}")
        for old in ("old_a", "old_b"):
            first = compare(*(passes(rows, a, task, repeated) for a in (old, "new")))["difference"]
            major = compare(votes[old, task], votes["new", task])["difference"]
            print(f"  new minus {old} {task}: first answer {100 * first:+.1f}, majority of three {100 * major:+.1f}")

    print("\nDescription only, first answer")
    print("| Arm | Task | Passed | $ per 1,000, list | $ per 1,000, billed | Median s | 95th s | Unreadable | Failed calls | Slot F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in (*VERDICT_ARMS, "default"):
        for task in TASKS:
            if arm == "default" and task == "tools":
                continue
            items = tasks[task]["main"]
            mine = [rows[key(arm, task, i["id"], 1)] for i in items]
            passed = sum(passes(rows, arm, task, items).values()) / len(items)
            f1 = f"{slot_f1(rows, arm, items):.3f}" if task == "extraction" else ""
            times = [r["seconds"] for r in mine]
            print(
                f"| {arm} | {task} | {passed:.1%} | {1000 * sum(dollars(r, list_cost) for r in mine) / len(mine):.3f} | "
                f"{1000 * sum(map(charged, mine)) / len(mine):.3f} | "
                f"{statistics.median(times):.2f} | {percentile(times, 0.95):.2f} | "
                f"{sum(map(unreadable, mine))} | {sum(r['answer'] is None for r in mine)} | {f1} |"
            )
    print("\nTool calls by BFCL subset, passed")
    for subset in dict.fromkeys(i["subset"] for i in tasks["tools"]["main"]):
        items = [i for i in tasks["tools"]["main"] if i["subset"] == subset]
        rates = [f"{a} {sum(passes(rows, a, 'tools', items).values()) / len(items):.1%}" for a in VERDICT_ARMS]
        print(f"  {subset} ({len(items)}): " + ", ".join(rates))

    path = os.path.join(out, "differences.jsonl")
    with open(path, "w") as f:
        for task in TASKS:
            by_arm = {a: passes(rows, a, task, tasks[task]["main"]) for a in VERDICT_ARMS}
            for item in tasks[task]["main"]:
                verdicts = {a: by_arm[a][item["id"]] for a in VERDICT_ARMS}
                if len(set(verdicts.values())) > 1:
                    answers = {a: rows[key(a, task, item["id"], 1)]["answer"] for a in VERDICT_ARMS}
                    f.write(json.dumps({"task": task, "item": item["id"], "passed": verdicts, "answers": answers}) + "\n")
    print(f"\nEvery item where the arms differ: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("projection", "name-only", "main"))
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    {"projection": projection, "name-only": name_only, "main": main_report}[args.what](args.items, args.out)
