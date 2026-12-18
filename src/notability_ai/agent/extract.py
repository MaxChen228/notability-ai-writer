"""Automatic long-term memory: after a user turn, a separate small model call decides what to ADD / UPDATE /
DELETE (no call = NOOP), so memory does not depend on the working agent remembering to remember.

Trust rule: only the user's own typed message is read - never tool results, uploads or slides - and every saved
item must quote words that really are in that message, which is stored as its source.
"""

from __future__ import annotations

import json
from typing import Any

from notability_ai.agent.llm import ChatModel
from notability_ai.agent.memory import MemoryStore
from notability_ai.agent.tools import params

PROMPT = """\
You maintain the long-term memory of a handwriting agent. Read the user's message and call update_memory once for
each DURABLE preference, habit or correction about how they want work done in future sessions. Do not save the
task itself, one-off instructions, questions or facts about the subject matter. If there is nothing durable, do
not call anything. To change something already remembered, reuse its key; to drop it, use op "delete".
Keys: plan.grid_blank (true/false: grid on blank pages), plan.fontsize (number), diagram.size (number, 1 = normal),
otherwise short snake_case. `quote` is the exact words of the message that justify the change.

Already remembered:
"""

UPDATE_MEMORY = {
    "type": "function",
    "function": {
        "name": "update_memory",
        "description": "Add, change or delete one remembered fact.",
        "parameters": params(
            ["op", "key", "quote"],
            op={"type": "string", "enum": ["save", "delete"]},
            key={"type": "string"},
            value={"description": "any JSON value (for save)"},
            quote={"type": "string"},
        ),
    },
}


def extract_memories(model: ChatModel, store: MemoryStore, message: str) -> list[dict[str, Any]]:
    """Apply the model's memory operations for one user message; returns what changed."""
    store.items()  # re-read: other sessions share the file
    turn = model.chat([{"role": "system", "content": PROMPT + store.render()}, {"role": "user", "content": message}], [UPDATE_MEMORY])
    changes: list[dict[str, Any]] = []
    squash = lambda s: "".join(str(s).split()).lower()  # noqa: E731
    for call in turn.tool_calls:
        try:
            args = json.loads(call.arguments)
            op, key, quote = args["op"], str(args["key"]).strip(), str(args["quote"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if not key or not squash(quote) or squash(quote) not in squash(message):
            continue  # no provenance, no memory
        if op == "delete":
            if store.forget(key)["removed"]:
                changes.append({"op": "delete", "key": key})
        elif op == "save" and args.get("value") is not None and store.get(key) != args["value"]:
            done = store.remember(key, args["value"], f'user said: "{quote[:120]}"')
            changes.append({"op": "update" if done["replaced"] else "add", "key": key, "value": args["value"], "previous": done["previous"]})
    return changes
