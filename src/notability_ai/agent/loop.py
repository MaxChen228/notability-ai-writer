"""The agent loop: model proposes tool calls, registry executes them, results go back, until a final answer.

    messages = [system(instructions + long-term memory), user(task)]
    repeat up to max_steps:
        turn = model.chat(messages, tool specs)
        no tool calls  -> done (turn.content is the answer)
        else           -> run each call through the registry, append one `tool` message per call

Stops early on `max_errors` consecutive failed tool calls (the model is stuck). Every turn and call is
written to the trace; `on_event` lets a UI show progress.
"""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from notability_ai.agent.llm import ChatModel
from notability_ai.agent.memory import MemoryStore
from notability_ai.agent.tools import Confirm, ToolRegistry
from notability_ai.agent.trace import Trace

OnEvent = Callable[[str, dict[str, Any]], None]


@dataclass
class RunResult:
    status: str  # done | incomplete | max_steps | stuck | stopped
    answer: str
    steps: int
    calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "steps": self.steps,
            "tool_calls": len(self.calls),
            "failed_calls": sum(not c["ok"] for c in self.calls),
            "usage": self.usage,
        }


@dataclass
class Agent:
    model: ChatModel
    tools: ToolRegistry
    instructions: str
    memory: MemoryStore | None = None
    max_steps: int = 40
    max_errors: int = 5
    confirm: Confirm | None = None
    trace: Trace = field(default_factory=lambda: Trace(None))
    on_event: OnEvent | None = None
    keep_images: int = 2  # image messages kept in full; older ones become their captions (context cost)
    confirm_tool: str | None = None  # verifying tool (e.g. "view_page"): a turn may not end on an unconfirmed edit
    edit_tools: frozenset[str] = frozenset()  # tools that mutate what confirm_tool verifies

    def system_prompt(self) -> str:
        if self.memory is None:
            return self.instructions
        return f"{self.instructions}\n\n## What you remember about this user\n{self.memory.render()}"

    def _emit(self, kind: str, **data: Any) -> None:
        self.trace.event(kind, **data)
        if self.on_event:
            self.on_event(kind, data)

    def conversation(self) -> Conversation:
        return Conversation(self)

    def run(self, task: str, messages: list[dict[str, Any]] | None = None, stop: threading.Event | None = None) -> RunResult:
        """One user turn. `messages`: an ongoing conversation (system message first) to continue in place;
        `stop`: set it to end the turn at the next safe point (between model calls / tool calls)."""
        if messages is None:
            messages = [{"role": "system", "content": self.system_prompt()}]
        messages.append({"role": "user", "content": task})
        specs = self.tools.specs()
        res = RunResult("max_steps", "", 0)
        errors = 0
        last_edit = last_view = 0  # completion gate: track the last successful edit vs confirm since
        reminders = 0
        stopped = lambda: stop is not None and stop.is_set()  # noqa: E731
        self._emit("start", model=self.model.name, task=task, tools=[s["function"]["name"] for s in specs])
        for step in range(1, self.max_steps + 1):
            if stopped():
                res.status = "stopped"
                break
            res.steps = step
            _prune_images(messages, self.keep_images)
            compact_history(messages)
            self._emit("model_call", step=step)
            turn = self.model.chat(messages, specs)
            for k, v in turn.usage.items():
                res.usage[k] = res.usage.get(k, 0) + v
            messages.append(turn.to_message())
            self._emit(
                "turn",
                step=step,
                content=turn.content,
                finish=turn.finish_reason,
                reasoning=turn.reasoning,
                usage=turn.usage,
                calls=[{"name": c.name, "arguments": c.arguments} for c in turn.tool_calls],
            )
            if not turn.tool_calls:
                cut = turn.finish_reason in ("length", "incomplete", "max_output_tokens", "content_filter")
                if not cut and self.confirm_tool and last_edit > last_view and reminders < 2:
                    reminders += 1  # completion gate: an unconfirmed edit may not end the turn (max 2 nudges)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[harness] You edited the work at step {last_edit} but have not confirmed it with "
                                f"{self.confirm_tool} since. Call {self.confirm_tool} on the affected region, fix "
                                "anything wrong, then finish."
                            ),
                        }
                    )
                    continue
                res.status, res.answer = ("incomplete" if cut else "done"), turn.content
                break
            shown: list[Any] = []
            for call in turn.tool_calls:
                if stopped():  # every tool call still needs a result message, or the history is invalid
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": '{"ok": false, "error": "stopped by the user"}'})
                    continue
                r = self.tools.call(call.name, call.arguments, self.confirm)
                shown += r.images
                content = r.to_content()
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                res.calls.append({"step": step, "name": call.name, "ok": r.ok, "seconds": r.seconds})
                self._emit("tool", step=step, name=call.name, arguments=_loads(call.arguments), ok=r.ok, seconds=r.seconds, result=content)
                errors = 0 if r.ok else errors + 1
                if r.ok and call.name in self.edit_tools:
                    last_edit = step
                if r.ok and call.name == self.confirm_tool:
                    last_view = step
            if shown:  # tool messages are text-only: the images follow as one user message
                messages.append(image_message(shown))
            if errors >= self.max_errors:
                res.status = "stuck"
                res.answer = f"stopped after {errors} consecutive failed tool calls"
                break
        self._emit("end", **res.summary())
        return res


def image_message(images: list[Any]) -> dict[str, Any]:
    """Chat-format user message carrying tool images (caption text + PNG data URLs)."""
    content: list[dict[str, Any]] = [{"type": "text", "text": "[tool images] " + "; ".join(c for c, _ in images)}]
    for _, png in images:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode(), "detail": "high"}})
    return {"role": "user", "content": content, "tool_images": True}


def compact_history(messages: list[dict[str, Any]], keep_full: int = 6, cap_chars: int = 100_000) -> None:
    """Bound context growth within a long turn: once the serialized history passes `cap_chars`, elide old
    tool RESULTS (beyond the last `keep_full`) to a short stub. The trace keeps the full record; the agent
    can re-fetch current state (view/read tools) — old results are the cheapest context to lose."""
    if sum(len(str(m.get("content", ""))) for m in messages) <= cap_chars:
        return
    idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    for i in idx[:-keep_full] if keep_full else idx:
        c = messages[i].get("content")
        if isinstance(c, str) and len(c) > 400 and "elided" not in c:
            messages[i] = {**messages[i], "content": c[:400] + f"\n…[elided {len(c) - 400} chars to bound context; full result in trace]"}


def _prune_images(messages: list[dict[str, Any]], keep: int) -> None:
    idx = [i for i, m in enumerate(messages) if m.get("tool_images") and isinstance(m.get("content"), list)]
    for i in idx[:-keep] if keep else idx:
        text = messages[i]["content"][0]["text"]
        messages[i] = {"role": "user", "content": text + " (image no longer shown; view again if needed)", "tool_images": True}


class Conversation:
    """Multi-turn chat with one agent: the history (and the system prompt, fixed at the start) persists."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": agent.system_prompt()}]

    def send(self, text: str, stop: threading.Event | None = None) -> RunResult:
        self.messages[0] = {"role": "system", "content": self.agent.system_prompt()}  # memory may have grown since this conversation started
        return self.agent.run(text, messages=self.messages, stop=stop)


def _loads(s: str) -> Any:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s
