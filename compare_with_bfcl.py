"""Does our tool-call scorer agree with BFCL's own file? Runs in this repository's CI. It executes BFCL's file.

    python3 compare_with_bfcl.py ast_checker.py data/items.json

ast_checker.py is BFCL's file at commit 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8, unchanged. Its imports from the
rest of that package are for Java, JavaScript and model names, so they are replaced with stand-ins here.
"""

import enum
import json
import sys
import types

import decoys
from scorers import openai_name, parse_object, score

MODEL = "gpt-6-luna"
Language = enum.Enum("Language", "PYTHON JAVA JAVASCRIPT")


def load(path):
    dots = types.SimpleNamespace(underscore_to_dot=True)
    stand_ins = {
        "bfcl_eval.constants.enums": {"Language": Language},
        "bfcl_eval.constants.model_config": {"MODEL_CONFIG_MAPPING": {MODEL: dots}},
        "bfcl_eval.constants.type_mappings": {"JAVA_TYPE_CONVERSION": {}, "JS_TYPE_CONVERSION": {}},
        "bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter": {"java_type_converter": None},
        "bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter": {"js_type_converter": None},
    }
    for name, values in stand_ins.items():
        parts = name.split(".")
        for end in range(1, len(parts)):
            package = sys.modules.setdefault(".".join(parts[:end]), types.ModuleType(".".join(parts[:end])))
            package.__path__ = []
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(values)
    checker = types.ModuleType("ast_checker")
    with open(path) as f:
        exec(compile(f.read(), path, "exec"), vars(checker))
    return checker


def theirs(checker, item, answer):
    """BFCL's verdict, or None when the answer never reaches its checker (no call, or arguments that are not JSON).

    An answer that crashes BFCL's checker is not accepted by it.
    """
    calls = [(name, parse_object(text)) for name, text in answer["calls"]]
    if not calls or any(arguments is None for _, arguments in calls):
        return None
    category = "multiple" if "multiple" in item["subset"] else "simple"
    try:
        result = checker.ast_checker(
            item["functions"], [{n: a} for n, a in calls], [item["reference"]], Language.PYTHON, category, MODEL
        )
    except Exception:
        return False
    return result["valid"]


ODD = [[], [[]], ["a"], [1], [1.0], [True], [None], [{}], {}, {"a": 1}, "", "a", 1, 1.0, True, None]


# How a model might write the same text another way. BFCL ignores some of these and not others.
SPELLINGS = {
    "upper case": str.upper,
    "quotes swapped": lambda t: t.translate(str.maketrans("'\"", "\"'")),
    **{f"{mark!r} added": lambda t, mark=mark: f"{t[:1]}{mark}{t[1:]}" for mark in " ,./-_*^'\"!:;\n"},
}


def respell(value, change):
    """The same value with every text in it changed, also inside lists and dictionaries."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [respell(v, change) for v in value]
    if isinstance(value, dict):
        return {k: respell(v, change) for k, v in value.items()}
    return value


def cases(items):
    for item in items:
        name, accepted = next(iter(item["reference"].items()))
        right = decoys.reference_arguments(item)

        def call(arguments, name=openai_name(name)):
            return {"text": None, "calls": [(name, json.dumps(arguments))]}

        yield item, call(right), "reference"
        for parameter, options in accepted.items():
            for option in options:
                if option != "":
                    value = decoys.as_argument(option)
                    yield item, call({**right, parameter: value}), f"accepted {parameter}"
                    for spelling, change in SPELLINGS.items():
                        if (changed := respell(value, change)) != value:
                            yield item, call({**right, parameter: changed}), f"{spelling} in {parameter}"
                if isinstance(option, list):
                    for change in (float, bool):
                        changed = [change(v) if type(v) is int else v for v in option]
                        yield item, call({**right, parameter: changed}), f"{change.__name__} in {parameter}"
            for value in ODD:
                yield item, call({**right, parameter: value}), f"{parameter} = {value!r}"
        if right:
            for _, answer, _, kind in decoys.tools([item]):
                yield item, answer, kind


def compare(checker, items):
    seen, different = 0, []
    for item, answer, kind in cases(items):
        want = theirs(checker, item, answer)
        if want is not None:
            seen += 1
            got = score("tools", answer, item)
            if want is not got:
                different.append((item["id"], kind, f"BFCL {want}", f"ours {got}"))
    return seen, different


if __name__ == "__main__":
    with open(sys.argv[2]) as f:
        data = json.load(f)
    tools = data["tasks"]["tools"]
    checker = load(sys.argv[1])
    count, found = compare(checker, tools["pilot"] + tools["main"])
    for item in data["removed_items"]:
        # Items we removed are compared on their reference answer, so a removal cannot hide a mistake in our scorer.
        try:
            answer = next(cases([item]))[1]
            want, got = theirs(checker, item, answer), score("tools", answer, item)
        except Exception as error:
            print(f"removed, no reference answer to compare: {item['id']} ({type(error).__name__})")
            continue
        count += 1
        if want is not got:
            found.append((item["id"], "removed item", f"BFCL {want}", f"ours {got}"))
    print("\n".join(map(str, found[:50])))
    print(f"{count} answers scored by both, {len(found)} differences")
    sys.exit(bool(found) or not count)
