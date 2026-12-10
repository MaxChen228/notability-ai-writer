"""Agent core tests: registry validation/gating, memory persistence, loop control flow (scripted model, no network)."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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

    @reg.tool("side effect", params(["x"], x={"type": "string"}), confirm=True)
    def publish(x):
        log.append(("publish", x))
        return "published"

    return reg


def _call(name, args, i="c"):
    return ToolCall(i, name, json.dumps(args))


def test_validate_subset():
    s = params(["n"], n={"type": "integer"}, tags={"type": "array", "items": {"type": "string"}},
               mode={"type": "string", "enum": ["a", "b"]})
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
    assert reg.call("publish", '{"x": "n"}', confirm=lambda n, a: True).ok
    assert log == [("add", 2, 3), ("publish", "n")]
    assert [s["function"]["name"] for s in reg.specs()] == ["add", "explode", "publish"]


def test_memory_persists_and_renders():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.json"
        m = MemoryStore(p)
        assert m.render() == "(nothing remembered yet)"
        assert m.remember("default_fontsize", 12, "user said")["replaced"] is False
        assert m.remember("default_fontsize", 13)["previous"] == 12
        m.remember("folder", "HW")
        m2 = MemoryStore(p)
        assert m2.get("default_fontsize") == 13
        assert m2.render().splitlines()[0].startswith("- default_fontsize: 13")
        assert m2.forget("folder")["removed"] and not MemoryStore(p).forget("folder")["removed"]


def test_loop_runs_tools_then_answers():
    log = []
    model = ScriptedModel([
        AssistantTurn("adding", [_call("add", {"a": 1, "b": 2}, "c1"), _call("explode", {}, "c2")]),
        AssistantTurn("the sum is 3"),
    ])
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "m.json")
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


def test_trace_written():
    from notability_ai.agent.trace import Trace

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.jsonl"
        model = ScriptedModel([AssistantTurn("", [_call("add", {"a": 1, "b": 1})]), AssistantTurn("2")])
        Agent(model, _registry([]), "I", trace=Trace(tp)).run("t")
        kinds = [json.loads(l)["kind"] for l in tp.read_text().splitlines()]
    assert kinds == ["start", "turn", "tool", "turn", "end"]


def test_handwriting_tools_offline():
    """Domain registry builds; workspace-only tools work without the engine or network."""
    from notability_ai.agent.handwriting import build_tools

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "m.json")
        mem.remember("plan.fontsize", 12)
        reg = build_tools(Path(td) / "ws", mem)
        assert {"capabilities", "inspect_source", "preview", "save_plan", "build", "publish", "sync_template",
                "adapt_layout", "style_status", "remember", "forget"} <= set(reg.tools)
        assert reg.tools["publish"].confirm and not reg.tools["build"].confirm
        plan = {"title": "T", "src_pdf": None, "flows": [{"page": 0, "region": [62, 40, 562, 760], "lines": ["x=1"]}]}
        r = reg.call("save_plan", json.dumps({"name": "hw", "plan": plan}))
        assert r.ok, r.data
        saved = json.loads((Path(td) / "ws" / "hw.json").read_text())
        assert saved["fontsize"] == 12 and saved["out"] == "hw.ntb"
        assert saved["compose"] == [{"images": []}] and "src_pdf" not in saved  # blank page default, nulls dropped
        assert not reg.call("save_plan", json.dumps({"name": "../x", "plan": plan})).ok
        assert not reg.call("build", '{"name": "missing"}').ok


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL AGENT TESTS PASSED!")
