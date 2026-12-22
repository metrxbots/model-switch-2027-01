"""Run the 120 decoys. Exit 1 if the scorers get one wrong.

    python3 check_scorers.py data/items.json
"""

import json
import sys

import decoys
from arms import TASKS
from scorers import openai_name, score


def usable(task, item):
    """Decoys change a slot or a required argument, so the item needs one, and no two slots alike."""
    if task == "extraction":
        return bool(item["reference"]) and len({tuple(p) for p in item["reference"]}) == len(item["reference"])
    if task == "tools":
        name, accepted = next(iter(item["reference"].items()))
        function = next(f for f in item["functions"] if openai_name(f["name"]) == openai_name(name))
        required = function["parameters"].get("required", [])
        # BFCL accepts leaving out an argument whose values include "". For a required one the decoys would contradict it.
        return bool(required) and all(accepted.get(p) and "" not in accepted[p] for p in required)
    return True


def check(data):
    wrong = []
    for task in TASKS:
        items = [i for i in data["tasks"][task]["pilot"] if usable(task, i)][:4]
        if len(items) < 4:
            raise ValueError(f"{task}: fewer than 4 items to make decoys from")
        wrong += [(task, *w) for w in decoys.check(task, items, data["context"]["labels"], score)]
    return wrong


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        found = check(json.load(f))
    print("\n".join(map(str, found)) or "120 of 120 decoys scored as expected")
    sys.exit(bool(found))
