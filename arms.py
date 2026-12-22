"""The arms, and the exact request body each one sends. Nothing else decides what a model sees."""

import json

from scorers import openai_name

OLD = {"temperature": 0, "max_completion_tokens": 512}
ARMS = {
    "old_a": ("gpt-4o-mini-2024-07-18", OLD),
    "old_b": ("gpt-4.1-mini-2025-04-14", OLD),
    "new": ("gpt-6-luna", {**OLD, "reasoning_effort": "none"}),
    # Never used for a verdict.
    "default": ("gpt-6-luna", {"max_completion_tokens": 4096}),
    "name_only": ("gpt-6-luna", {"temperature": 0, "max_tokens": 512}),
}
VERDICT_ARMS = ("old_a", "old_b", "new")
TASKS = ("classification", "extraction", "tools")

JSON_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def to_json_schema(node):
    """BFCL's parameter description as JSON Schema. Only the type names change."""
    if isinstance(node, list):
        return [to_json_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            out[key] = JSON_TYPES.get(value, value)
        elif key == "properties":
            out[key] = {name: to_json_schema(child) for name, child in value.items()}
        else:
            out[key] = to_json_schema(value)
    return out


def classification_messages(item, context):
    labels = "\n".join(context["labels"])
    return [
        {
            "role": "system",
            "content": "Sort a bank customer's message into one category. Reply with JSON only, in the form "
            '{"label": "<category>"}. Use a category exactly as written in this list:\n' + labels,
        },
        {"role": "user", "content": item["text"]},
    ]


def extraction_messages(item, context):
    def ask(row):
        slots = context["intent_slots"].get(row["intent"], [])
        lines = [f"- {s}: {context['slot_descriptions'][s]}" for s in slots] or ["(this intent has no slots)"]
        return f"Intent: {row['intent']}\nSlots:\n" + "\n".join(lines) + f"\nUtterance: {row['text']}"

    messages = [
        {
            "role": "system",
            "content": "Extract the slot values from an utterance spoken to a voice assistant. Copy each value from the "
            'utterance word for word. Reply with JSON only, in the form {"slots": [{"slot": "<name>", "value": "<text>"}]}. '
            'If no listed slot is mentioned, reply {"slots": []}.',
        }
    ]
    for example in context["examples"]:
        answer = {"slots": [{"slot": s, "value": v} for s, v in example["reference"]]}
        messages += [{"role": "user", "content": ask(example)}, {"role": "assistant", "content": json.dumps(answer)}]
    return messages + [{"role": "user", "content": ask(item)}]


def build_request(arm, task, item, context):
    model, settings = ARMS[arm]
    # Without `service_tier`, a project set to priority processing would pay more than the prices in ledger.py.
    body = {"model": model, "service_tier": "default", **settings}
    if task == "tools":
        if arm == "default":
            raise ValueError("the default arm has no tool calls")
        body["messages"] = item["messages"]
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": openai_name(f["name"]),
                    "description": f.get("description", ""),
                    "parameters": to_json_schema(f["parameters"]),
                },
            }
            for f in item["functions"]
        ]
        if arm != "name_only":
            body["tool_choice"] = "auto"
    else:
        write = classification_messages if task == "classification" else extraction_messages
        body["messages"] = write(item, context)
        body["response_format"] = {"type": "json_object"}
    return body


def output_limit(body):
    return body.get("max_completion_tokens") or body["max_tokens"]
