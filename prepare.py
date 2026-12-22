"""Turn the downloaded public files into items.json. Run once; the result is published.

    python3 prepare.py fetch  downloads/     # needs the owner's yes: name, source and size are in SOURCES
    python3 prepare.py build  downloads/ data/

`build` needs pyarrow for the two Parquet files. Everything else in this folder uses the standard library.
"""

import hashlib
import json
import os
import random
import re
import sys
import urllib.request

import decoys
from scorers import BFCL_TYPES, openai_name, score
from slots import SLOT_DESCRIPTIONS

SEED = 20270105
EXAMPLES, PILOT, REPEATED = 8, 100, 500

HF = "https://huggingface.co/datasets"
BFCL = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/"
    "berkeley-function-call-leaderboard/bfcl_eval/data"
)
SUBSETS = ("simple_python", "multiple", "live_simple", "live_multiple")
SOURCES = {
    "banking77.parquet": f"{HF}/PolyAI/banking77/resolve/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/"
    "data/test-00000-of-00001.parquet",
    "massive.parquet": f"{HF}/AmazonScience/massive/resolve/ed58ac423a2f4121720918bf5301577edce4ffd3/"
    "en-US/test/0000.parquet",
    **{f"{s}.json": f"{BFCL}/BFCL_v4_{s}.json" for s in SUBSETS},
    **{f"{s}.answers.json": f"{BFCL}/possible_answer/BFCL_v4_{s}.json" for s in SUBSETS},
}
# Listed as wrong in https://github.com/ShishirPatil/gorilla/issues/1406
KNOWN_WRONG = {"live_multiple_964-207-0", "live_simple_112-68-0", "live_simple_106-63-0", "live_multiple_507-149-4"}


def fetch(folder):
    os.makedirs(folder, exist_ok=True)
    for name, url in SOURCES.items():
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
        with open(os.path.join(folder, name), "wb") as f:
            f.write(body)
        print(f"{name}  {len(body)} bytes  sha256 {hashlib.sha256(body).hexdigest()}")


def read_parquet(path):
    """(rows, {column: [label names]})"""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    return table.to_pylist(), {k: v["names"] for k, v in features.items() if isinstance(v, dict) and "names" in v}


def read_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def classification_items(rows, names):
    return [
        {"id": f"banking77-{i:04d}", "text": r["text"], "reference": names["label"][r["label"]]} for i, r in enumerate(rows)
    ]


def slots_in(annotated):
    """'wake me at [time : five am]' -> [['time', 'five am']]"""
    return [[slot.strip(), value.strip()] for slot, value in re.findall(r"\[([^:\[\]]+):([^\[\]]*)\]", annotated)]


def extraction_items(rows, names):
    return [
        {
            "id": f"massive-{r['id']}",
            "text": r["utt"],
            "intent": names["intent"][r["intent"]],
            "reference": slots_in(r["annot_utt"]),
        }
        for r in rows
    ]


def tool_items(subset, rows, answers):
    truth = {a["id"]: a["ground_truth"] for a in answers}
    return [
        {
            "id": r["id"],
            "subset": subset,
            "messages": r["question"][0],
            "functions": r["function"],
            "reference": truth[r["id"]][0],
        }
        for r in rows
    ]


def schema_fault(node):
    """What makes a parameter description invalid as JSON Schema, or None. OpenAI would refuse the request."""
    kind = node.get("type") if isinstance(node, dict) else None
    if not isinstance(kind, str) or kind not in {*BFCL_TYPES, "object", "number", "null"}:
        return "an unknown type"
    if "enum" in node and not (isinstance(node["enum"], list) and node["enum"]):
        return "`enum` is not a list of values"
    if kind in ("array", "tuple") and not isinstance(node.get("items"), dict):
        return "an array without items"
    required, properties = node.get("required", []), node.get("properties", {})
    if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
        return "`required` is not a list of names"
    if len(set(required)) != len(required):
        return "`required` has a name twice"
    if not isinstance(properties, dict):
        return "`properties` is not an object"
    children = [*properties.values(), *([node["items"]] if "items" in node else [])]
    return next((fault for child in children if (fault := schema_fault(child))), None)


def problem(item):
    """Why a tool item cannot be used, or None."""
    names = [openai_name(f["name"]) for f in item["functions"]]
    if item["id"] in KNOWN_WRONG:
        return "listed as wrong in BFCL issue 1406"
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", n) for n in names):
        return "a tool name OpenAI's name rule does not accept"
    if fault := next((x for f in item["functions"] if (x := schema_fault(f["parameters"]))), None):
        return f"not valid JSON Schema: {fault}"
    wanted = next(f for f in item["functions"] if f["name"] == next(iter(item["reference"])))
    for detail in wanted["parameters"].get("properties", {}).values():
        if detail["type"] not in BFCL_TYPES or detail.get("items", {"type": "any"})["type"] not in BFCL_TYPES:
            return "a type BFCL's checker does not know"
    try:
        name, arguments = next(iter(item["reference"])), decoys.reference_arguments(item)
        if score("tools", {"text": None, "calls": [(openai_name(name), json.dumps(arguments))]}, item):
            return None
    except Exception as error:
        return f"the reference cannot be scored: {type(error).__name__}"
    return "the reference answer fails the scorer"


def split(task, items):
    """Fixed draw: examples first (extraction only), then pilot, then main."""
    items = sorted(items, key=lambda i: i["id"])
    if len({i["id"] for i in items}) != len(items):
        raise ValueError(f"{task}: two items share an id")
    random.Random(f"{SEED}:{task}").shuffle(items)
    taken = EXAMPLES if task == "extraction" else 0
    main = items[taken + PILOT :]
    return {
        "examples": items[:taken],
        "pilot": items[taken : taken + PILOT],
        "main": main,
        "repeated": [i["id"] for i in main[:REPEATED]],
    }


def assemble(classification, extraction, tools, labels):
    removed = {i["id"]: why for i in tools if (why := problem(i))}
    intent_slots = {}
    for item in extraction:
        intent_slots.setdefault(item["intent"], set()).update(slot for slot, _ in item["reference"])
    used = set().union(*intent_slots.values())
    if missing := used - SLOT_DESCRIPTIONS.keys():
        raise ValueError(f"no description for slots {sorted(missing)}")
    tasks = {
        "classification": split("classification", classification),
        "extraction": split("extraction", extraction),
        "tools": split("tools", [i for i in tools if i["id"] not in removed]),
    }
    context = {
        "labels": sorted(labels),
        "intent_slots": {k: sorted(v) for k, v in sorted(intent_slots.items())},
        "slot_descriptions": {k: SLOT_DESCRIPTIONS[k] for k in sorted(used)},
        "examples": tasks["extraction"].pop("examples"),
    }
    for name in ("classification", "tools"):
        tasks[name].pop("examples")
    removed_items = [i for i in tools if i["id"] in removed]
    return {"seed": SEED, "context": context, "tasks": tasks, "removed": removed, "removed_items": removed_items}


def write(data, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "items.json"), "w") as f:
        # Not sorted: the models read tool parameters in the order BFCL wrote them.
        json.dump(data, f, indent=1)


def build(folder, out):
    def path(name):
        return os.path.join(folder, name)

    rows, names = read_parquet(path("banking77.parquet"))
    classification, labels = classification_items(rows, names), names["label"]
    extraction = extraction_items(*read_parquet(path("massive.parquet")))
    tools = [
        item
        for s in SUBSETS
        for item in tool_items(s, read_lines(path(f"{s}.json")), read_lines(path(f"{s}.answers.json")))
    ]
    data = assemble(classification, extraction, tools, labels)
    write(data, out)
    for task, parts in data["tasks"].items():
        print(f"{task}: {len(parts['pilot'])} pilot, {len(parts['main'])} main")
    print(f"removed {len(data['removed'])}: {json.dumps(data['removed'], indent=1)}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["fetch"] and len(sys.argv) == 3:
        fetch(sys.argv[2])
    elif sys.argv[1:2] == ["build"] and len(sys.argv) == 4:
        build(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
