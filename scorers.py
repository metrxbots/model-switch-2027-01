"""Pass or fail for one answer. No model judges another.

Tool calls follow the rules for one Python call in BFCL's ast_checker.py
(ShishirPatil/gorilla, commit 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8, Apache 2.0),
rewritten here so nothing from that package has to be installed or run.
"""

import json
import re

BFCL_TYPES = {
    "string": str, "integer": int, "float": float, "boolean": bool,
    "array": list, "tuple": list, "dict": dict, "any": str,
}


def parse_object(text):
    """The JSON object in a reply, or None. Nothing is repaired."""
    try:
        value = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def tidy(text):
    return " ".join(str(text).lower().split())


def score_classification(text, reference):
    reply = parse_object(text)
    label = reply.get("label") if reply else None
    return isinstance(label, str) and tidy(label) == tidy(reference)


def slot_pairs(text):
    """The set of (slot, value) pairs in a reply, or None when it is not usable."""
    reply = parse_object(text)
    slots = reply.get("slots") if reply else None
    if not isinstance(slots, list):
        return None
    pairs = set()
    for slot in slots:
        if not isinstance(slot, dict):
            return None
        name, value = slot.get("slot"), slot.get("value")
        if not isinstance(name, str) or not isinstance(value, (str, int, float)) or isinstance(value, bool):
            return None
        pairs.add((tidy(name), tidy(value)))
    return pairs


def reference_pairs(reference):
    return {(tidy(name), tidy(value)) for name, value in reference}


def score_extraction(text, reference):
    return slot_pairs(text) == reference_pairs(reference)


# ── Tool calls ────────────────────────────────────────────────────────────────


def _clean(value):
    if type(value) is str:
        return re.sub(r"[ \,\.\/\-\_\*\^]", "", value).lower().replace("'", '"')
    return value


def _answer_type(accepted):
    return next((type(a) for a in accepted if a != ""), None)


def _type_check(value, accepted, expected, nested):
    """(valid, is_variable), as BFCL's type_checker: nesting is checked one level deep."""
    answer_type = _answer_type(accepted)
    is_variable = answer_type is not None and answer_type != expected
    if type(value) is expected:
        if nested is None:
            return True, is_variable
        for answer in accepted:
            if type(answer) is not list or all(_type_check(v, answer, nested, None)[0] for v in value):
                return True, is_variable
        return False, False
    if answer_type is not None and type(value) is answer_type:
        return True, True
    return False, False


def _dict_ok(value, accepted):
    if type(value) is not dict:
        return False
    for answer in accepted:
        if type(answer) is not dict:
            continue
        known = all(k in answer and _clean(v) in [_clean(a) for a in answer[k]] for k, v in value.items())
        if known and all(k in value or "" in options for k, options in answer.items()):
            return True
    return False


def _list_of_dicts_ok(value, accepted):
    # BFCL compares lengths first, so an empty list matches the "" that marks an optional parameter.
    return (value == [] and "" in accepted) or any(
        type(answer) is list and len(answer) == len(value) and all(_dict_ok(v, [a]) for v, a in zip(value, answer))
        for answer in accepted
    )


def _value_ok(value, accepted, expected, nested, is_variable):
    if not is_variable:
        if expected is dict:
            return _dict_ok(value, accepted)
        if expected is list and nested is dict:
            return _list_of_dicts_ok(value, accepted)
        if expected is str:
            return _clean(value) in [_clean(a) for a in accepted if type(a) is str]
        if expected is list:
            return [_clean(v) for v in value] in [[_clean(a) for a in answer] for answer in accepted]
    return value in accepted


def openai_name(name):
    return name.replace(".", "_")


def score_tool_call(calls, functions, reference):
    """calls: [(name, arguments JSON text)]. reference: {function name: {parameter: [accepted values]}}."""
    if len(calls) != 1:
        return False
    name, text = calls[0]
    wanted, accepted = next(iter(reference.items()))
    function = next(f for f in functions if f["name"] == wanted)
    arguments = parse_object(text)
    if name != openai_name(wanted) or arguments is None:
        return False
    details = function["parameters"]["properties"]
    if any(p not in arguments for p in function["parameters"].get("required", [])):
        return False
    for parameter, value in arguments.items():
        if parameter not in details or parameter not in accepted:
            return False
        kind = details[parameter]["type"]
        expected = BFCL_TYPES[kind]
        nested = BFCL_TYPES[details[parameter]["items"]["type"]] if kind in ("array", "tuple") else None
        if kind == "float" and type(value) is int:
            try:
                value = float(value)
            except OverflowError:
                return False
        valid, is_variable = _type_check(value, accepted[parameter], expected, nested)
        if not valid or not _value_ok(value, accepted[parameter], expected, nested, is_variable):
            return False
    return all(p in arguments or "" in options for p, options in accepted.items())


def score(task, answer, item):
    """answer: {"text": str or None, "calls": [(name, arguments)]}, or None when the call never succeeded."""
    if answer is None:
        return False
    if task == "classification":
        return score_classification(answer["text"], item["reference"])
    if task == "extraction":
        return score_extraction(answer["text"], item["reference"])
    return score_tool_call(answer["calls"], item["functions"], item["reference"])
