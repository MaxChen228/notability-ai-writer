"""Tool registry: declarations the model sees (OpenAI `tools` format) + validated, sandboxed dispatch.

A tool is a plain function taking keyword arguments and returning JSON-able data. The registry
  - validates arguments against the tool's JSON schema (the subset tools here use) before calling,
  - gates side-effecting tools behind a confirmation callback,
  - turns every failure into an error result the model can read and recover from (never raises into the loop),
  - truncates oversized results so one tool cannot flood the context.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

Handler = Callable[..., Any]
Confirm = Callable[[str, Dict[str, Any]], bool]

MAX_RESULT_CHARS = 6000
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Handler
    confirm: bool = False  # side effect outside the workspace (e.g. publishing to Notability)

    def spec(self) -> Dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class ToolResult:
    name: str
    ok: bool
    data: Any
    seconds: float = 0.0

    def to_content(self) -> str:
        body = {"ok": self.ok, ("result" if self.ok else "error"): self.data}
        s = json.dumps(body, ensure_ascii=False, default=str)
        if len(s) > MAX_RESULT_CHARS:
            s = s[:MAX_RESULT_CHARS] + f'..." [truncated {len(s) - MAX_RESULT_CHARS} chars]'
        return s


def params(required: Optional[List[str]] = None, **props: Dict[str, Any]) -> Dict[str, Any]:
    """Shorthand for an object schema: params(["a"], a={"type": "string", "description": ...})."""
    return {"type": "object", "properties": props, "required": list(required or []), "additionalProperties": False}


def validate(schema: Dict[str, Any], value: Any, path: str = "$") -> List[str]:
    """Errors for the JSON-schema subset used by tool declarations (type/enum/required/properties/items)."""
    errs: List[str] = []
    t = schema.get("type")
    if t:
        py = _TYPES[t]
        if not isinstance(value, py) or (t in ("integer", "number") and isinstance(value, bool)):
            return [f"{path}: expected {t}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not in {schema['enum']}")
    if t == "object":
        props = schema.get("properties", {})
        errs += [f"{path}.{k}: required" for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties") is False:
            errs += [f"{path}.{k}: unknown argument" for k in value if k not in props]
        req = set(schema.get("required", []))
        for k, v in value.items():
            if v is None and k not in req:  # models often send null for "not given"
                continue
            if k in props:
                errs += validate(props[k], v, f"{path}.{k}")
    if t == "array" and "items" in schema:
        for i, v in enumerate(value):
            errs += validate(schema["items"], v, f"{path}[{i}]")
    return errs


@dataclass
class ToolRegistry:
    tools: Dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> Tool:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self.tools[tool.name] = tool
        return tool

    def tool(self, description: str, parameters: Optional[Dict[str, Any]] = None, confirm: bool = False,
             name: Optional[str] = None) -> Callable[[Handler], Handler]:
        """Decorator form: @reg.tool("...", params([...], ...))."""
        def deco(fn: Handler) -> Handler:
            self.register(Tool(name or fn.__name__, description, parameters or params(), fn, confirm))
            return fn
        return deco

    def specs(self) -> List[Dict[str, Any]]:
        return [t.spec() for t in self.tools.values()]

    def call(self, name: str, arguments: str, confirm: Optional[Confirm] = None) -> ToolResult:
        t0 = time.perf_counter()

        def done(ok: bool, data: Any) -> ToolResult:
            return ToolResult(name, ok, data, round(time.perf_counter() - t0, 3))

        tool = self.tools.get(name)
        if tool is None:
            return done(False, f"unknown tool {name!r}; available: {sorted(self.tools)}")
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as e:
            return done(False, f"arguments are not valid JSON: {e}")
        errs = validate(tool.parameters, args) if isinstance(args, dict) else ["$: expected object"]
        if errs:
            return done(False, {"invalid_arguments": errs})
        args = {k: v for k, v in args.items() if v is not None}  # null optional -> handler default
        if tool.confirm and not (confirm and confirm(name, args)):
            return done(False, "declined by the user (confirmation required); do not retry - report instead")
        try:
            return done(True, tool.handler(**args))
        except Exception as e:  # the model sees the failure and can adapt; the loop keeps running
            return done(False, f"{type(e).__name__}: {str(e)[:800]}")
