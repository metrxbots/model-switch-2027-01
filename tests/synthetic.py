"""Made-up items in the same shape as the public files, so tests need no download."""

import random

from prepare import assemble

WORDS = "amber birch cedar delta ember fjord grove heron inlet jetty".split()


def tool_item(i, subset="simple_python"):
    word = WORDS[i % 10]
    return {
        "id": f"{subset}_{i}",
        "subset": subset,
        "messages": [{"role": "user", "content": f"Book {i} seats to {word}"}],
        "functions": [
            {
                "name": "travel.book",
                "description": "Book seats",
                "parameters": {
                    "type": "dict",
                    "required": ["city", "seats"],
                    "properties": {
                        "city": {"type": "string", "description": "where"},
                        "seats": {"type": "integer", "description": "how many"},
                        "price": {"type": "float", "description": "limit"},
                        "tags": {"type": "array", "items": {"type": "string"}, "description": "tags"},
                    },
                },
            },
            {"name": "other", "description": "no", "parameters": {"type": "dict", "properties": {}, "required": []}},
        ],
        "reference": {
            "travel.book": {"city": [word, f"{word} city"], "seats": [i], "price": [5.0, ""], "tags": [["a", "b"], ""]}
        },
    }


def data(classification=300, extraction=300, tools=300):
    r = random.Random(1)
    labels = [f"label_{n}" for n in range(20)]
    return assemble(
        [{"id": f"c{i:05d}", "text": f"message {i}", "reference": r.choice(labels)} for i in range(classification)],
        [
            {
                "id": f"e{i:05d}",
                "text": f"wake me at {i} in {WORDS[i % 10]}",
                "intent": "alarm_set",
                "reference": [["time", str(i)], ["place_name", WORDS[i % 10]]] if i % 3 else [],
            }
            for i in range(extraction)
        ],
        [tool_item(i, ("simple_python", "live_multiple")[i % 2]) for i in range(tools)],
        labels,
    )
