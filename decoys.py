"""Answers the scorers must reject, and answers they must accept, made from the references by code."""

import json


def _reply(value):
    return {"text": json.dumps(value), "calls": []}


def _slots(pairs):
    return _reply({"slots": [{"slot": s, "value": v} for s, v in pairs]})


def classification(items, labels):
    for item in items:
        right = item["reference"]
        wrong = next(label for label in labels if label != right)
        yield item, _reply({"label": right}), True, "reference"
        yield item, _reply({"label": "  " + right.upper() + " "}), True, "case and spaces"
        yield item, _reply({"note": "x", "label": right}), True, "extra key"
        yield item, _reply({"label": wrong}), False, "wrong label"
        yield item, _reply({"label": [right]}), False, "label is a list"
        yield item, _reply({"category": right}), False, "wrong key"
        yield item, {"text": right, "calls": []}, False, "not JSON"
        yield item, {"text": '{"label": "' + right, "calls": []}, False, "broken JSON"
        yield item, {"text": "", "calls": []}, False, "empty"
        yield item, None, False, "failed call"


def extraction(items):
    for item in items:
        pairs = item["reference"]
        if not pairs:
            raise ValueError("extraction decoys need an item with at least one slot")
        name, value = pairs[0]
        yield item, _slots(pairs), True, "reference"
        yield item, _slots(list(reversed(pairs))), True, "other order"
        yield item, _slots([(s, "  " + v.upper()) for s, v in pairs]), True, "case and spaces"
        yield item, _slots(pairs[1:]), False, "dropped slot"
        yield item, _slots([*pairs, ("zz_other", "x")]), False, "extra slot"
        yield item, _slots([(name, value + " extra"), *pairs[1:]]), False, "changed value"
        yield item, _slots([("zz_other", value), *pairs[1:]]), False, "wrong slot name"
        yield item, _reply({"slots": {name: value}}), False, "slots is not a list"
        yield item, {"text": '{"slots": [', "calls": []}, False, "broken JSON"
        yield item, {"text": "", "calls": []}, False, "empty"


def as_argument(value):
    """One accepted value as a model would send it.

    BFCL lists the options for each key of a dictionary one level down, also for a dictionary inside a list. Below that,
    its checker compares the value as it stands.
    """

    def fill(options):
        return {k: next(o for o in v if o != "") for k, v in options.items() if any(o != "" for o in v)}

    if isinstance(value, dict):
        return fill(value)
    if isinstance(value, list):
        return [fill(v) if isinstance(v, dict) else v for v in value]
    return value


def reference_arguments(item):
    """The first accepted value of every parameter that has one."""
    accepted = next(iter(item["reference"].values()))
    return {p: as_argument(next(o for o in v if o != "")) for p, v in accepted.items() if any(o != "" for o in v)}


def tools(items):
    for item in items:
        name = next(iter(item["reference"])).replace(".", "_")
        accepted = next(iter(item["reference"].values()))
        function = next(f for f in item["functions"] if f["name"].replace(".", "_") == name)
        right = reference_arguments(item)
        required = function["parameters"].get("required", [])

        def call(arguments, called=name):
            return {"text": None, "calls": [(called, json.dumps(arguments))]}

        yield item, call(right), True, "reference"
        yield item, call(dict(reversed(right.items()))), True, "other order"
        yield item, call({p: v for p, v in right.items() if "" not in accepted[p]}), True, "optional left out"
        first = required[0] if required else next(iter(right))
        yield item, call({**right, first: "zz wrong value"}), False, "wrong value"
        without = call({p: v for p, v in right.items() if p != first})
        yield item, without, first not in required and "" in accepted[first], "missing required"
        yield item, call({**right, "zz_unknown": 1}), False, "unknown argument"
        yield item, call(right, "zz_other"), False, "wrong function"
        yield item, {"text": None, "calls": call(right)["calls"] * 2}, False, "two calls"
        yield item, {"text": None, "calls": [(name, '{"a": ')]}, False, "broken JSON"
        yield item, {"text": json.dumps(right), "calls": []}, False, "answered in text"


def check(task, items, labels, score):
    """[(item id, decoy, expected, got)] for every decoy the scorer gets wrong. Four items make 40 decoys."""
    made = {
        "classification": lambda: classification(items, labels),
        "extraction": lambda: extraction(items),
        "tools": lambda: tools(items),
    }[task]()
    return [(i["id"], kind, want, got) for i, a, want, kind in made if (got := score(task, a, i)) != want]
