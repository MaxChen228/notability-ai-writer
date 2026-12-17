"""Automatic memory: only quoted words of the user's own message are saved; preferences are enforced."""

import json
import time

from notability_ai.agent import AssistantTurn, MemoryStore, ScriptedModel, ToolCall
from notability_ai.agent.extract import extract_memories
from notability_ai.course import CourseIndex
from notability_ai.studio.session import Studio


def _ops(*ops):
    return AssistantTurn("", [ToolCall(f"c{i}", "update_memory", json.dumps(o)) for i, o in enumerate(ops)])


def test_add_update_delete_and_provenance(tmp_path):
    store = MemoryStore(tmp_path / "m.json")
    save = {"op": "save", "key": "plan.fontsize", "value": 15, "quote": "write bigger"}
    invented = {"op": "save", "key": "plan.folder", "value": "X", "quote": "put it in X"}
    assert [c["op"] for c in extract_memories(ScriptedModel([_ops(save, invented)]), store, "Please WRITE  bigger from now on")] == ["add"]
    assert store.get("plan.fontsize") == 15 and store.get("plan.folder") is None
    assert "write bigger" in store.entries["plan.fontsize"]["source"]
    newer = {**save, "value": 16, "quote": "even bigger"}
    assert extract_memories(ScriptedModel([_ops(newer)]), store, "even bigger")[0]["op"] == "update"
    drop = {"op": "delete", "key": "plan.fontsize", "quote": "forget the size"}
    assert extract_memories(ScriptedModel([_ops(drop)]), store, "forget the size") and not store.entries


def test_studio_learns_and_enforces_across_restart(tmp_path):
    op = {"op": "save", "key": "plan.grid_blank", "value": True, "quote": "I want a grid"}
    mem = tmp_path / "m.json"
    course = CourseIndex(tmp_path / "course")
    studio = Studio(
        "a", lambda: ScriptedModel([AssistantTurn("ok")]), root=tmp_path, memory_path=mem, course=course, extractor=lambda: ScriptedModel([_ops(op)])
    )
    assert not studio.doc.pages[0].grid
    studio.send("I want a grid")
    for _ in range(200):
        if not studio.busy:
            break
        time.sleep(0.05)
    assert studio.doc.pages[0].grid
    restarted = Studio("b", lambda: ScriptedModel([]), root=tmp_path, memory_path=mem, course=course)
    assert restarted.doc.pages[0].grid  # a new session, a new process: still remembered
