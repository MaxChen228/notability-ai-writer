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

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .llm import ChatModel
from .memory import MemoryStore
from .tools import Confirm, ToolRegistry
from .trace import Trace

OnEvent = Callable[[str, Dict[str, Any]], None]


@dataclass
class RunResult:
    status: str  # done | max_steps | stuck
    answer: str
    steps: int
    calls: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {"status": self.status, "answer": self.answer, "steps": self.steps, "tool_calls": len(self.calls),
                "failed_calls": sum(not c["ok"] for c in self.calls), "usage": self.usage}


@dataclass
class Agent:
    model: ChatModel
    tools: ToolRegistry
    instructions: str
    memory: Optional[MemoryStore] = None
    max_steps: int = 40
    max_errors: int = 5
    confirm: Optional[Confirm] = None
    trace: Trace = field(default_factory=lambda: Trace(None))
    on_event: Optional[OnEvent] = None

    def system_prompt(self) -> str:
        if self.memory is None:
            return self.instructions
        return f"{self.instructions}\n\n## What you remember about this user\n{self.memory.render()}"

    def _emit(self, kind: str, **data: Any) -> None:
        self.trace.event(kind, **data)
        if self.on_event:
            self.on_event(kind, data)

    def run(self, task: str) -> RunResult:
        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt()},
                                          {"role": "user", "content": task}]
        specs = self.tools.specs()
        res = RunResult("max_steps", "", 0)
        errors = 0
        self._emit("start", model=self.model.name, task=task, tools=[s["function"]["name"] for s in specs])
        for step in range(1, self.max_steps + 1):
            res.steps = step
            turn = self.model.chat(messages, specs)
            for k, v in turn.usage.items():
                res.usage[k] = res.usage.get(k, 0) + v
            messages.append(turn.to_message())
            self._emit("turn", step=step, content=turn.content, finish=turn.finish_reason,
                       calls=[{"name": c.name, "arguments": c.arguments} for c in turn.tool_calls])
            if not turn.tool_calls:
                res.status, res.answer = "done", turn.content
                break
            for call in turn.tool_calls:
                r = self.tools.call(call.name, call.arguments, self.confirm)
                content = r.to_content()
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                res.calls.append({"step": step, "name": call.name, "ok": r.ok, "seconds": r.seconds})
                self._emit("tool", step=step, name=call.name, arguments=_loads(call.arguments), ok=r.ok,
                           seconds=r.seconds, result=content)
                errors = 0 if r.ok else errors + 1
            if errors >= self.max_errors:
                res.status = "stuck"
                res.answer = f"stopped after {errors} consecutive failed tool calls"
                break
        self._emit("end", **res.summary())
        return res


def _loads(s: str) -> Any:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s
