"""Chat-model boundary: OpenAI chat-completions format, any compatible provider.

The loop only depends on the `ChatModel` protocol; `OpenAIChatModel` is the one real implementation
(OpenAI today; any server speaking /chat/completions would be one more PROVIDERS entry).
Credentials come from the environment or from `~/.secrets/<provider>.env` (KEY=VALUE lines); they are never
logged or put into the trace.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

SECRETS = Path.home() / ".secrets"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text, exactly as the model produced it


@dataclass
class AssistantTurn:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    reasoning: str = ""  # the model's reasoning summary, when the backend provides one (not sent back as content)

    def to_message(self) -> dict[str, Any]:
        """Back into the OpenAI message shape, for the conversation history."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return msg


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn: ...


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str | None
    key_env: str
    default_model: str
    secrets_file: str
    api: str = "chat"  # "chat" (/chat/completions, portable) | "responses" (/responses, OpenAI's newer endpoint)
    base_url_env: str | None = None
    max_tokens: int | None = None  # chat api: room for reasoning + answer where the server default is small


PROVIDERS: dict[str, Provider] = {
    # gpt-6-* reject function tools on /chat/completions unless reasoning is off -> Responses API.
    "openai": Provider("openai", None, "OPENAI_API_KEY", "gpt-6-luna", "openai.env", api="responses"),
    # build.nvidia.com (the course's models, free key): OpenAI-compatible, the omni model also reads page images.
    "nvidia": Provider(
        "nvidia",
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia.env",
        max_tokens=32768,  # reasoning tokens count too: 8192 was spent before the first tool call
    ),
}  # another OpenAI-compatible endpoint is one more entry here.


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


class _OpenAIBase:
    """Credentials, endpoint and model resolution shared by both wire formats."""

    def __init__(self, provider: str = "openai", model: str | None = None, base_url: str | None = None, effort: str | None = None, timeout: float = 300.0):
        from openai import OpenAI

        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; one of {sorted(PROVIDERS)}")
        p = PROVIDERS[provider]
        env = {**_read_env_file(SECRETS / p.secrets_file), **os.environ}
        key = env.get(p.key_env)
        if not key:
            raise RuntimeError(f"{p.key_env} not set (env or {SECRETS / p.secrets_file})")
        # NBW_LLM_MODEL names a model of the default provider only: another provider would reject it
        self.name = model or (env.get("NBW_LLM_MODEL") if provider == "openai" else None) or p.default_model
        self.max_tokens = p.max_tokens
        self.provider = provider
        self.effort = effort
        url = base_url or (env.get(p.base_url_env) if p.base_url_env else None) or p.base_url
        self._client = OpenAI(api_key=key, base_url=url, timeout=timeout, max_retries=2)


class OpenAIChatModel(_OpenAIBase):
    """/chat/completions with function tools: works with any OpenAI-compatible server."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        kw: dict[str, Any] = {"model": self.name, "messages": [{k: v for k, v in m.items() if k != "tool_images"} for m in messages]}
        if tools:
            kw.update(tools=tools, tool_choice="auto")
        if self.effort:
            kw["reasoning_effort"] = self.effort
        if self.max_tokens:
            kw["max_tokens"] = self.max_tokens
        r = self._client.chat.completions.create(**kw)
        ch = r.choices[0]
        m = ch.message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (m.tool_calls or []) if getattr(c, "function", None) is not None]
        u = r.usage
        usage = {"prompt": u.prompt_tokens, "completion": u.completion_tokens} if u else {}
        content, reasoning = _split_thinking(m.content or "")
        return AssistantTurn(content, calls, usage, ch.finish_reason or "", getattr(m, "reasoning_content", None) or reasoning)


def _split_thinking(text: str) -> tuple[str, str]:
    """Open reasoning models may inline `<think>…</think>` in the content: (answer, reasoning)."""
    head, sep, tail = text.rpartition("</think>")
    if not sep:
        return text, ""
    return tail.strip(), head.replace("<think>", "").strip()


class OpenAIResponsesModel(_OpenAIBase):
    """/responses with function tools. The loop's history stays in chat format; it is translated per request.

    Reasoning continuity: the raw output items of each turn (reasoning + message + function calls) are cached
    by their call ids and re-sent verbatim for that turn, so the model keeps its reasoning across tool calls.
    """

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self._items: dict[tuple, list[dict[str, Any]]] = {}
        self.on_thinking: Callable[[str], None] | None = None  # set -> stream, reasoning text as it arrives

    @staticmethod
    def _tool(spec: dict[str, Any]) -> dict[str, Any]:
        f = spec["function"]
        return {
            "type": "function",
            "name": f["name"],
            "description": f.get("description", ""),
            "parameters": f["parameters"],
            "strict": False,
        }  # strict needs all-required schemas

    def _input(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "tool":
                out.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
            elif role == "assistant":
                calls = m.get("tool_calls") or []
                cached = self._items.get(tuple(c["id"] for c in calls)) if calls else None
                if cached:
                    out.extend(cached)
                    continue
                if m.get("content"):
                    out.append({"role": "assistant", "content": m["content"]})
                out.extend({"type": "function_call", "call_id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in calls)
            elif isinstance(m["content"], list):  # multimodal user message (chat parts -> Responses parts)
                parts = []
                for p in m["content"]:
                    if p["type"] == "text":
                        parts.append({"type": "input_text", "text": p["text"]})
                    elif p["type"] == "image_url":
                        parts.append({"type": "input_image", "image_url": p["image_url"]["url"], "detail": p["image_url"].get("detail", "auto")})
                out.append({"role": role, "content": parts})
            else:
                out.append({"role": role, "content": m["content"]})
        return out

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        kw: dict[str, Any] = {"model": self.name, "input": self._input(messages)}
        if tools:
            kw.update(tools=[self._tool(t) for t in tools], tool_choice="auto")
        kw["reasoning"] = {"summary": "auto", **({"effort": self.effort} if self.effort else {})}
        r = self._stream(kw) if self.on_thinking else self._client.responses.create(**kw)
        reasoning = "\n\n".join(s.text for it in r.output if it.type == "reasoning" for s in (it.summary or []))
        calls = [ToolCall(it.call_id, it.name, it.arguments or "{}") for it in r.output if it.type == "function_call"]
        if calls:
            self._items[tuple(c.id for c in calls)] = [it.model_dump(exclude_none=True) for it in r.output]
        u = r.usage
        usage = {"prompt": u.input_tokens, "completion": u.output_tokens} if u else {}
        finish = r.status if r.status != "completed" else ("tool_calls" if calls else "stop")
        return AssistantTurn(r.output_text or "", calls, usage, finish, reasoning)

    def _stream(self, kw: dict[str, Any]):
        """Same request, streamed: reasoning-summary text goes to on_thinking as it is produced."""
        final = None
        for ev in self._client.responses.create(stream=True, **kw):
            if ev.type == "response.reasoning_summary_text.delta":
                self.on_thinking(ev.delta)
            elif ev.type == "response.reasoning_summary_part.done":
                self.on_thinking("\n\n")
            elif ev.type in ("response.completed", "response.incomplete", "response.failed"):
                final = ev.response
        if final is None:
            raise RuntimeError("stream ended without a final response")
        return final


def make_model(provider: str = "openai", model: str | None = None, api: str | None = None, effort: str | None = None) -> ChatModel:
    api = api or PROVIDERS[provider].api if provider in PROVIDERS else api
    cls = {"chat": OpenAIChatModel, "responses": OpenAIResponsesModel}.get(api or "chat")
    if cls is None:
        raise ValueError(f"unknown api {api!r}; chat | responses")
    return cls(provider, model, effort=effort)


class ScriptedModel:
    """Deterministic stand-in for tests and dry runs: returns the given turns in order."""

    name = "scripted"

    def __init__(self, turns: list[AssistantTurn]):
        self.turns = list(turns)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages, tools) -> AssistantTurn:
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        if not self.turns:
            return AssistantTurn("(script exhausted)", finish_reason="stop")
        return self.turns.pop(0)
