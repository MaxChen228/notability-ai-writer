"""Agent core tests: registry validation/gating, memory persistence, loop control flow (scripted model, no network)."""

import json

from notability_ai.agent import Agent, AssistantTurn, MemoryStore, ScriptedModel, ToolCall, ToolRegistry, params
from notability_ai.agent.tools import validate


def _registry(log):
    reg = ToolRegistry()

    @reg.tool("add", params(["a", "b"], a={"type": "integer"}, b={"type": "integer"}))
    def add(a, b):
        log.append(("add", a, b))
        return a + b

    @reg.tool("explode")
    def explode():
        raise RuntimeError("boom")

    @reg.tool("side effect", params(["x"], x={"type": "string"}), confirm=True, describe=lambda x: f"will publish {x}")
    def publish(x):
        log.append(("publish", x))
        return "published"

    @reg.tool("conditional", params([], dry={"type": "boolean"}), confirm=lambda a: a.get("dry", True) is False)
    def sync(dry=True):
        return dry

    @reg.tool("required null", params(["value"], value={"description": "any"}))
    def keep(value):
        return value

    return reg


def _call(name, args, i="c"):
    return ToolCall(i, name, json.dumps(args))


def test_validate_subset():
    s = params(["n"], n={"type": "integer"}, tags={"type": "array", "items": {"type": "string"}}, mode={"type": "string", "enum": ["a", "b"]})
    assert validate(s, {"n": 1, "tags": ["x"], "mode": "a"}) == []
    errs = validate(s, {"n": True, "tags": [1], "mode": "c", "zzz": 0})
    assert any("expected integer" in e for e in errs)  # bool is not an integer
    assert any("$.tags[0]" in e for e in errs) and any("not in" in e for e in errs) and any("unknown" in e for e in errs)
    assert validate(s, {}) == ["$.n: required"]


def test_registry_errors_are_results_not_exceptions():
    log = []
    reg = _registry(log)
    assert reg.call("add", '{"a": 2, "b": 3}').data == 5
    assert not reg.call("nope", "{}").ok
    assert not reg.call("add", "{bad json").ok
    assert "invalid_arguments" in reg.call("add", '{"a": "2"}').data
    r = reg.call("explode", "{}")
    assert not r.ok and "boom" in r.data
    assert not reg.call("publish", '{"x": "n"}').ok  # no confirm callback -> declined
    seen = []
    assert reg.call("publish", '{"x": "n"}', confirm=lambda n, a, d: seen.append(d) or True).ok
    assert seen == ["will publish n"]
    assert log == [("add", 2, 3), ("publish", "n")]
    assert [s["function"]["name"] for s in reg.specs()][:3] == ["add", "explode", "publish"]
    assert reg.call("sync", "{}").ok and reg.call("sync", '{"dry": null}').data is True  # dry default: no confirm
    assert not reg.call("sync", '{"dry": false}').ok  # real run needs confirmation
    r = reg.call("keep", '{"value": null}')
    assert r.ok and r.data is None  # required null reaches the handler


def test_memory_persists_and_renders(tmp_path):
    p = tmp_path / "m.json"
    m = MemoryStore(p)
    assert m.render() == "(nothing remembered yet)"
    assert m.remember("default_fontsize", 12, "user said")["replaced"] is False
    assert m.remember("default_fontsize", 13)["previous"] == 12
    m.remember("folder", "HW")
    m2 = MemoryStore(p)
    assert m2.get("default_fontsize") == 13
    assert m2.render().splitlines()[0].startswith("- default_fontsize: 13")
    assert [i["key"] for i in m2.items()] == ["default_fontsize", "folder"]
    assert m2.forget("folder")["removed"] and not MemoryStore(p).forget("folder")["removed"]


def test_loop_runs_tools_then_answers(tmp_path):
    log = []
    model = ScriptedModel(
        [
            AssistantTurn("adding", [_call("add", {"a": 1, "b": 2}, "c1"), _call("explode", {}, "c2")]),
            AssistantTurn("the sum is 3"),
        ]
    )
    mem = MemoryStore(tmp_path / "m.json")
    mem.remember("likes", "boxed answers")
    res = Agent(model, _registry(log), "INSTR", memory=mem).run("add 1 and 2")
    assert res.status == "done" and res.answer == "the sum is 3" and res.steps == 2
    assert [(c["name"], c["ok"]) for c in res.calls] == [("add", True), ("explode", False)]
    second = model.seen[1]
    assert "INSTR" in second[0]["content"] and "boxed answers" in second[0]["content"]
    assert second[2]["tool_calls"][0]["function"]["name"] == "add"
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert json.loads(tool_msgs[0]["content"]) == {"ok": True, "result": 3}


def test_loop_limits():
    looping = ScriptedModel([AssistantTurn("", [_call("add", {"a": 1, "b": 1})]) for _ in range(10)])
    res = Agent(looping, _registry([]), "I", max_steps=3).run("t")
    assert res.status == "max_steps" and res.steps == 3
    failing = ScriptedModel([AssistantTurn("", [_call("explode", {})]) for _ in range(10)])
    res = Agent(failing, _registry([]), "I", max_errors=2).run("t")
    assert res.status == "stuck" and res.steps == 2


def test_conversation_and_stop():
    import threading

    model = ScriptedModel([AssistantTurn("first"), AssistantTurn("", [_call("add", {"a": 1, "b": 1}, "x1"), _call("add", {"a": 2, "b": 2}, "x2")])])
    conv = Agent(model, _registry([]), "I").conversation()
    assert conv.send("one").answer == "first"
    stop = threading.Event()
    stop.set()
    assert conv.send("two", stop=stop).status == "stopped"
    assert [m["role"] for m in conv.messages] == ["system", "user", "assistant", "user"]  # stopped before calling
    stop2 = threading.Event()
    reg = _registry([])
    orig = reg.tools["add"].handler
    reg.tools["add"] = reg.tools["add"].__class__("add", "add", reg.tools["add"].parameters, lambda a, b: (stop2.set(), orig(a, b))[1])
    conv2 = Agent(ScriptedModel([AssistantTurn("", [_call("add", {"a": 1, "b": 1}, "y1"), _call("add", {"a": 2, "b": 2}, "y2")])]), reg, "I").conversation()
    r = conv2.send("go", stop=stop2)
    tool_ids = [m["tool_call_id"] for m in conv2.messages if m["role"] == "tool"]
    assert r.status == "stopped" and tool_ids == ["y1", "y2"]  # second call answered as stopped, history valid


def test_tool_images():
    from notability_ai.agent.llm import OpenAIResponsesModel
    from notability_ai.agent.tools import Visual

    reg = ToolRegistry()

    @reg.tool("look", params(["n"], n={"type": "integer"}))
    def look(n):
        return Visual({"n": n}, [(f"img{n}", b"PNG" + bytes([n]))])

    turns = [AssistantTurn("", [_call("look", {"n": i}, f"l{i}")]) for i in range(3)] + [AssistantTurn("done")]
    agent = Agent(ScriptedModel(turns), reg, "I", keep_images=1)
    conv = agent.conversation()
    assert conv.send("go").answer == "done"
    imgs = [m for m in conv.messages if m.get("tool_images")]
    assert len(imgs) == 3
    assert all(isinstance(m["content"], str) for m in imgs[:2]) and isinstance(imgs[2]["content"], list)
    assert imgs[2]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    tool_msg = next(m for m in conv.messages if m["role"] == "tool")
    assert "img0" in tool_msg["content"] and "base64" not in tool_msg["content"]  # text result names the image
    fake = OpenAIResponsesModel.__new__(OpenAIResponsesModel)
    fake._items = {}
    parts = fake._input([imgs[2]])[0]["content"]
    assert parts[0]["type"] == "input_text" and parts[1]["type"] == "input_image"
    assert parts[1]["image_url"].startswith("data:image/png")


def test_trace_written(tmp_path):
    from notability_ai.agent.trace import Trace, read_events

    tp = tmp_path / "t.jsonl"
    model = ScriptedModel([AssistantTurn("", [_call("add", {"a": 1, "b": 1})]), AssistantTurn("2")])
    Agent(model, _registry([]), "I", trace=Trace(tp)).run("t")
    kinds = [json.loads(l)["kind"] for l in tp.read_text().splitlines()]
    assert kinds == ["start", "model_call", "turn", "tool", "model_call", "turn", "end"]
    evs = read_events(tp)
    assert [e["kind"] for e in evs] == kinds and read_events(tp, limit=2)[-1]["kind"] == "end"
    assert read_events(tmp_path / "missing.jsonl") == []


def test_turn_event_carries_usage(tmp_path):
    from notability_ai.agent.trace import Trace, read_events

    tp = tmp_path / "t.jsonl"
    turn = AssistantTurn("", [_call("add", {"a": 1, "b": 1})], usage={"total_tokens": 42, "input_tokens": 30, "output_tokens": 12})
    Agent(ScriptedModel([turn, AssistantTurn("2")]), _registry([]), "I", trace=Trace(tp)).run("t")
    turns = [e for e in read_events(tp) if e["kind"] == "turn"]
    assert turns[0]["usage"] == {"total_tokens": 42, "input_tokens": 30, "output_tokens": 12}


def test_handwriting_tools_offline(tmp_path):
    """Domain registry builds; workspace-only tools work without the engine or network."""
    from notability_ai.agent.handwriting import build_tools

    mem = MemoryStore(tmp_path / "m.json")
    mem.remember("plan.fontsize", 12)
    reg = build_tools(tmp_path / "ws", mem)
    assert {
        "capabilities",
        "inspect_source",
        "preview",
        "save_plan",
        "build",
        "publish",
        "sync_template",
        "adapt_layout",
        "style_status",
        "remember",
        "forget",
        "audit_card",
        "make_practice_sheet",
        "publish_practice_sheet",
        "ingest_practice",
    } <= set(reg.tools)
    assert reg.tools["sync_template"].needs_confirm({"dry": False}) and not reg.tools["sync_template"].needs_confirm({})
    assert reg.tools["publish"].confirm and not reg.tools["build"].confirm
    plan = {"title": "T", "src_pdf": None, "flows": [{"page": 0, "label": None, "region": [62, 40, 562, 760], "lines": ["x=1"]}]}
    r = reg.call("save_plan", json.dumps({"name": "hw", "plan": plan}))
    assert r.ok, r.data
    saved = json.loads((tmp_path / "ws" / "hw.json").read_text())
    assert saved["fontsize"] == 12 and saved["out"] == "hw.ntb"
    assert saved["compose"] == [{"images": []}] and "src_pdf" not in saved  # blank page default, nulls dropped
    assert "label" not in saved["flows"][0]  # nested nulls dropped too
    ws = tmp_path / "ws"
    (ws / "hw.ntb").write_bytes(b"x")
    import os
    import time as _t

    os.utime(ws / "hw.ntb", (_t.time() - 60, _t.time() - 60))  # plan newer than the build
    r = reg.call("publish", '{"name": "hw"}', confirm=lambda *a: True)
    assert not r.ok and "changed after the last build" in r.data
    assert not reg.call("save_plan", json.dumps({"name": "../x", "plan": plan})).ok
    assert not reg.call("build", '{"name": "missing"}').ok


def test_nbw_tools_run_in_process(monkeypatch):
    import subprocess

    import pytest

    from notability_ai.agent.handwriting import NbwError, nbw
    from notability_ai.cli import run

    def no_spawn(*a, **k):
        raise AssertionError("agent tool spawned a subprocess")

    monkeypatch.setattr(subprocess, "run", no_spawn)
    assert nbw("glyphs")["symbols"] > 0
    assert run(["glyphs"])["symbols"] == nbw("glyphs")["symbols"]
    with pytest.raises(NbwError, match="--title is required"):
        nbw("publish", "/nonexistent/x.ntb")


def test_completion_gate_requires_confirm_after_edit():
    """An edit followed by a bare finish is not done: the loop must demand the confirming tool first."""
    log = []
    reg = ToolRegistry()

    @reg.tool("draw", params([]))
    def draw():
        log.append("draw")
        return "drawn"

    @reg.tool("view_page", params([]))
    def view_page():
        log.append("view")
        return "seen"

    kw = dict(confirm_tool="view_page", edit_tools=frozenset({"draw"}))
    turns = [
        AssistantTurn("", [_call("draw", {}, "d1")]),
        AssistantTurn("premature done"),
        AssistantTurn("", [_call("view_page", {}, "v1")]),
        AssistantTurn("confirmed done"),
    ]
    res = Agent(ScriptedModel(turns), reg, "I", **kw).run("t")
    assert res.status == "done" and res.answer == "confirmed done" and log == ["draw", "view"]
    # Two reminders max: a model that insists on finishing without confirming is eventually let go.
    stubborn = [AssistantTurn("", [_call("draw", {}, "d1")]), AssistantTurn("x"), AssistantTurn("y"), AssistantTurn("z done")]
    res2 = Agent(ScriptedModel(stubborn), reg, "I", **kw).run("t")
    assert res2.status == "done" and res2.answer == "z done" and log == ["draw", "view", "draw"]


def test_compact_history_elides_old_tool_results():
    from notability_ai.agent.loop import compact_history

    msgs = [{"role": "system", "content": "s"}] + [{"role": "tool", "content": "x" * 5000} for _ in range(10)]
    compact_history(msgs, keep_full=2, cap_chars=10_000)
    tool = [m for m in msgs if m["role"] == "tool"]
    assert len(tool[0]["content"]) < 1000 and "elided" in tool[0]["content"]
    assert tool[-1]["content"] == "x" * 5000 and tool[-2]["content"] == "x" * 5000  # newest untouched
    before = [len(m["content"]) for m in tool]
    compact_history(msgs, keep_full=2, cap_chars=10_000)  # idempotent: stubs are not re-elided
    assert [len(m["content"]) for m in tool] == before


def test_conversation_system_prompt_refreshes_memory(tmp_path):
    mem = MemoryStore(tmp_path / "m.json")
    model = ScriptedModel([AssistantTurn("one"), AssistantTurn("two")])
    conv = Agent(model, _registry([]), "INSTR", memory=mem).conversation()
    conv.send("first")
    mem.remember("diagram.size", 2.0)  # learned mid-session must reach the NEXT turn's system prompt
    conv.send("second")
    assert "diagram.size" in model.seen[1][0]["content"]
