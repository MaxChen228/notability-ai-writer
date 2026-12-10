"""Studio tests: live document (write/overflow/erase/upload/export) and a session driven by a scripted model."""
import json
import sys
import tempfile
import threading
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import fitz  # noqa: E402

from notability_ai.agent import AssistantTurn, ScriptedModel, ToolCall  # noqa: E402
from notability_ai.studio.document import Document, stroke_path  # noqa: E402
from notability_ai.studio.session import Studio  # noqa: E402


def _pdf(path: Path) -> bytes:
    d = fitz.open()
    p = d.new_page(width=612, height=792)
    p.insert_text((62, 80), "1. Solve x+1=2.", fontsize=11)
    p.insert_text((62, 400), "2. Solve 2x=6.", fontsize=11)
    d.save(str(path))
    return path.read_bytes()


def test_document():
    with tempfile.TemporaryDirectory() as td:
        doc = Document(Path(td) / "s")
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
        reloaded = Document(Path(td) / "s")
        assert [b.id for b in reloaded.blocks] == [b.id for b in doc.blocks]
        assert reloaded.blocks[0].strokes == doc.blocks[0].strokes  # stored, not re-randomised

        doc2 = Document(Path(td) / "u")
        r = doc2.add_upload("../quiz one.pdf", _pdf(Path(td) / "q.pdf"))
        assert r["file"] == "quiz one.pdf" and r["pages_added"] == 1 and len(doc2.pages) == 1  # replaced the blank
        d = doc2.describe()["pages"][0]
        assert d["kind"] == "pdf" and "Solve x+1=2" in d["text"] and d["zones"]
        assert doc2.background_png(0).exists()
        doc2.add_page(grid=True)
        doc2.write(["a=b"], page=1)
        out = doc2.export_ntb(Path(td) / "e" / "n.ntb")
        assert out["pages"] == 2 and out["strokes"] > 0 and Path(out["ntb"]).exists()
        try:
            doc2.write(["a"], page=7)
            raise AssertionError("page out of range accepted")
        except ValueError:
            pass


def test_editing_and_undo():
    with tempfile.TemporaryDirectory() as td:
        doc = Document(Path(td) / "s")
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
        assert Document(Path(td) / "s").blocks[0].bbox == b1.bbox  # undo is saved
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


def test_session():
    with tempfile.TemporaryDirectory() as td:
        turns = [
            AssistantTurn("", [ToolCall("a", "read_document", "{}")]),
            AssistantTurn("", [ToolCall("b", "write", json.dumps({"lines": ["x=1"], "page": 0}))]),
            AssistantTurn("", [ToolCall("c", "publish", "{}")]),
            AssistantTurn("wrote x=1 on page 1"),
        ]
        model = ScriptedModel(turns)
        st = Studio("t", lambda: model, root=Path(td), memory_path=Path(td) / "mem.json")
        st.upload("q.pdf", _pdf(Path(td) / "q.pdf"))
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
        st2 = Studio("t", lambda: ScriptedModel([]), root=Path(td), memory_path=Path(td) / "mem.json")
        assert st2.conv.messages[1:] == st.conv.messages[1:] and st2.chat == st.chat  # survives a restart


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL STUDIO TESTS PASSED!")
