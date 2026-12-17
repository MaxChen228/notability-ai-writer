"""Studio tests: live document (write/overflow/erase/upload/export) and a session driven by a scripted model."""

import json
import threading
from pathlib import Path

import fitz

from notability_ai.agent import AssistantTurn, ScriptedModel, ToolCall
from notability_ai.studio.document import Document, stroke_path
from notability_ai.studio.session import Studio


def _pdf(path: Path) -> bytes:
    d = fitz.open()
    p = d.new_page(width=612, height=792)
    p.insert_text((62, 80), "1. Solve x+1=2.", fontsize=11)
    p.insert_text((62, 400), "2. Solve 2x=6.", fontsize=11)
    d.save(str(path))
    return path.read_bytes()


def test_document(tmp_path):
    doc = Document(tmp_path / "s")
    b1, r1 = doc.write(["x+1=2", r"\boxed{x=1}"])
    assert r1["lines_written"] == 2 and not r1["not_written"] and b1.strokes
    assert b1.lines[1] == {"t": "x=1", "box": True}
    assert stroke_path(b1.strokes[0]).startswith("M")
    b2, _ = doc.write(["y=3"])
    assert b2.bbox[1] > b1.bbox[3]  # default region: below the previous block
    _, r3 = doc.write([f"z_{i}=0" for i in range(80)])  # far more than a page
    assert r3["not_written"] and r3["lines_written"] > 5
    doc.erase(b2.id)
    assert b2.id not in [b.id for b in doc.blocks]
    reloaded = Document(tmp_path / "s")
    assert [b.id for b in reloaded.blocks] == [b.id for b in doc.blocks]
    assert reloaded.blocks[0].strokes == doc.blocks[0].strokes  # stored, not re-randomised

    doc2 = Document(tmp_path / "u")
    r = doc2.add_upload("../quiz one.pdf", _pdf(tmp_path / "q.pdf"))
    assert r["file"] == "quiz one.pdf" and r["pages_added"] == 1 and len(doc2.pages) == 1  # replaced the blank
    d = doc2.describe()["pages"][0]
    assert d["kind"] == "pdf" and "Solve x+1=2" in d["text"] and d["zones"]
    assert doc2.background_png(0).exists()
    doc2.add_page(grid=True)
    doc2.write(["a=b"], page=1)
    out = doc2.export_ntb(tmp_path / "e" / "n.ntb")
    assert out["pages"] == 2 and out["strokes"] > 0 and Path(out["ntb"]).exists()
    try:
        doc2.write(["a"], page=7)
        raise AssertionError("page out of range accepted")
    except ValueError:
        pass


def test_editing_and_undo(tmp_path):
    doc = Document(tmp_path / "s")
    b1, _ = doc.write(["a=1"])
    before = [list(s["raw_bezier"][:2]) if "raw_bezier" in s else s["pts"][0][:2] for s in b1.strokes]
    b1m = doc.move(b1.id, 10, 20)
    assert b1m.bbox[0] == b1.bbox[0] + 10 and b1m.bbox[1] == b1.bbox[1] + 20
    first = b1m.strokes[0]
    x, y = (first["raw_bezier"][0], first["raw_bezier"][1]) if "raw_bezier" in first else first["pts"][0][:2]
    assert abs(x - before[0][0] - 10) < 1e-6 and abs(y - before[0][1] - 20) < 1e-6
    assert b1.bbox != b1m.bbox  # the old object is untouched (undo snapshots rely on it)
    doc.add_page()
    b2, _ = doc.write(["b=2"], page=1)
    doc.set_title("HW")
    doc.delete_page(0)
    assert len(doc.pages) == 1 and [b.page for b in doc.blocks] == [0] and doc.blocks[0].id == b2.id
    assert doc.undo() and len(doc.pages) == 2 and {b.id for b in doc.blocks} == {b1.id, b2.id}
    assert doc.undo() and doc.title == "Untitled"
    assert doc.undo() and [b.id for b in doc.blocks] == [b1.id]  # write undone
    assert doc.undo() and len(doc.pages) == 1  # add_page undone
    assert doc.undo() and doc.blocks[0].bbox == b1.bbox  # move undone
    assert Document(tmp_path / "s").blocks[0].bbox == b1.bbox  # undo is saved
    assert doc.undo() and not doc.blocks  # first write undone
    assert not doc.undo()  # nothing left
    doc.delete_page(0)
    assert len(doc.pages) == 1  # never zero pages


def _wait(studio: Studio) -> None:
    for _ in range(600):
        if not studio.busy:
            return
        threading.Event().wait(0.05)
    raise AssertionError("turn did not finish")


def test_session(tmp_path):
    turns = [
        AssistantTurn("", [ToolCall("a", "read_document", "{}")]),
        AssistantTurn("", [ToolCall("b", "write", json.dumps({"lines": ["x=1"], "page": 0}))]),
        AssistantTurn("", [ToolCall("c", "publish", "{}")]),
        AssistantTurn("", [ToolCall("d", "view_page", '{"page": 0}')]),  # completion gate: confirm the edit first
        AssistantTurn("wrote x=1 on page 1"),
    ]
    model = ScriptedModel(turns)
    st = Studio("t", lambda: model, root=tmp_path, memory_path=tmp_path / "mem.json")
    st.upload("q.pdf", _pdf(tmp_path / "q.pdf"))
    q = st.subscribe()
    assert q.get_nowait()["type"] == "state"

    def decline():  # the user clicks "no" once the question shows up
        for _ in range(1200):
            if st._pending:
                return [st.resolve(k, False) for k in list(st._pending)]
            threading.Event().wait(0.05)

    threading.Thread(target=decline, daemon=True).start()
    assert st.send("answer it")
    assert not st.send("again")  # one turn at a time
    _wait(st)
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    kinds = [e["type"] for e in events]
    assert "block" in kinds and "confirm" in kinds and "confirm_done" in kinds
    assert next(e for e in events if e["type"] == "confirm_done")["ok"] is False  # declined: nothing published
    assert "[the user uploaded q.pdf, pages 1-1]" in json.dumps(st.conv.messages)
    assert st.chat[-1] == {"role": "agent", "text": "wrote x=1 on page 1"}
    assert len(st.doc.blocks) == 1
    v = st.agent.tools.call("view_page", '{"page": 0, "region": [40, 40, 300, 200]}')
    assert v.ok and v.images and v.images[0][1][:8] == b"\x89PNG\r\n\x1a\n"
    assert not st.agent.tools.call("view_page", '{"page": 5}').ok
    st.edit("move", block=st.doc.blocks[0].id, dx=5, dy=5)
    st.edit("title", title="Quiz")
    assert st.edit("undo") == {"ok": True}
    assert any("the user moved block" in n for n in st._notes) and st.doc.title != "Quiz"
    st.edit("erase", block=st.doc.blocks[0].id)
    assert not st.doc.blocks and any("erased" in n for n in st._notes)
    st.doc.undo()
    st2 = Studio("t", lambda: ScriptedModel([]), root=tmp_path, memory_path=tmp_path / "mem.json")
    assert st2.conv.messages[1:] == st.conv.messages[1:] and st2.chat == st.chat  # survives a restart


def test_memory_trace_panels(tmp_path):
    """Memory panel backend, tool-call details in chat items, trace events with usage, HTTP routes."""
    import urllib.request

    from notability_ai.studio.server import serve

    turns = [
        AssistantTurn("", [ToolCall("a", "remember", json.dumps({"key": "plan.fontsize", "value": 12, "source": "panel test"}))]),
        AssistantTurn("remembered"),
    ]
    st = Studio("p", lambda: ScriptedModel(turns), root=tmp_path, memory_path=tmp_path / "mem.json")
    q = st.subscribe()
    st.send("remember my fontsize")
    _wait(st)
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    assert "memory" in [e["type"] for e in events]  # agent-side remember broadcasts to open panels
    entries = st.memory.items()
    assert entries == [{"key": "plan.fontsize", "value": 12, "source": "panel test", "updated": entries[0]["updated"]}]
    tool_items = [i for i in st.chat if i["role"] == "tool"]
    assert tool_items and tool_items[0]["tool"] == "remember" and tool_items[0]["ok"] is True
    args0 = tool_items[0]["args"]
    assert (json.loads(args0) if isinstance(args0, str) else args0)["key"] == "plan.fontsize" and "seconds" in tool_items[0]
    assert "plan.fontsize" in tool_items[0]["result"]
    evs = st.trace_events()
    assert [e["kind"] for e in evs] == ["start", "model_call", "turn", "tool", "model_call", "turn", "end"]
    assert "usage" in evs[2] and evs[2]["calls"][0]["name"] == "remember"

    srv = serve(st, 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        got = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/memory", timeout=5).read())
        assert got["entries"][0]["key"] == "plan.fontsize"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/memory",
            data=json.dumps({"op": "remember", "key": "plan.grid_blank", "value": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        got = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert {e["key"] for e in got["entries"]} == {"plan.fontsize", "plan.grid_blank"}
        assert got["entries"][1]["source"] == "user (studio)"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/memory",
            data=json.dumps({"op": "forget", "key": "plan.fontsize"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        got = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert [e["key"] for e in got["entries"]] == ["plan.grid_blank"]
        got = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/trace", timeout=5).read())
        assert got["events"][-1]["kind"] == "end"
    finally:
        srv.shutdown()
    assert st.memory_forget("plan.grid_blank")["removed"] and st.memory.items() == []


def test_replay_recording(tmp_path):
    """Every UI event of a run is recorded in order (replay.jsonl) for stroke-by-stroke re-play; state is not."""
    import urllib.request

    from notability_ai.studio.server import serve

    turns = [
        AssistantTurn("drawing a NOT", [ToolCall("a", "draw", json.dumps({"items": [{"kind": "not", "id": "n1", "at": [200, 200]}], "page": 0}))]),
        AssistantTurn("looking", [ToolCall("b", "view_page", '{"page": 0}')]),
        AssistantTurn("drew a NOT gate"),
    ]
    st = Studio("r", lambda: ScriptedModel(turns), root=tmp_path, memory_path=tmp_path / "mem.json")
    st.subscribe()
    assert st.send("draw a NOT gate")
    _wait(st)
    evs = st.replay_events()
    types = [e["type"] for e in evs]
    assert "state" not in types and "block" in types and "look" in types and "chat" in types and "agent" in types
    assert types.index("block") < types.index("look")  # draw happens before the look that checks it
    blk = next(e for e in evs if e["type"] == "block")
    assert blk["block"]["paths"] and blk["block"]["id"] == st.doc.blocks[0].id
    srv = serve(st, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        got = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/replay", timeout=5).read())
        assert [e["type"] for e in got["events"]] == types
    finally:
        srv.shutdown()


def test_view_page_returns_structured_blocks(tmp_path):
    """view_page pairs the image with the blocks intersecting the shown area (ids as data, not ink),
    so the agent can refer to a label/gate without reading gray tags off the picture."""
    st = Studio("v", lambda: None, root=tmp_path, memory_path=tmp_path / "mem.json")
    r = st.agent.tools.call("draw", json.dumps({"items": [{"kind": "resistor", "id": "r1", "at": [200, 200], "label": "R1"}]}))
    assert r.ok, r.data
    ids = {b["block"]: b["what"] for b in r.data["blocks"]}
    v = st.agent.tools.call("view_page", '{"page": 0}')
    assert v.ok and v.images
    got = {b["block"]: b["what"] for b in v.data["blocks"]}
    assert got == ids and any("resistor" in w for w in got.values())
    far = st.agent.tools.call("view_page", '{"page": 0, "region": [500, 620, 600, 720]}')
    assert far.ok and far.data["blocks"] == []  # nothing drawn in that corner
