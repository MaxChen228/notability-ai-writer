"""The note-management agent: CLI wiring, confirm gates and the hand-off, against a fake account."""

import json

import pymupdf

from notability_ai import cloud
from notability_ai.agent import Agent, AssistantTurn, MemoryStore, ScriptedModel, ToolCall
from notability_ai.manager.agent import INSTRUCTIONS
from notability_ai.manager.library import Library
from notability_ai.manager.tools import build_tools

NOTES = [
    {"id": "n1", "title": "Unit 11 latch notes", "folder": None, "content": ["PDF"], "favorite": False, "updated_at": "2026-12-01"},
    {"id": "n2", "title": "calc hw", "folder": "微積分2", "content": ["HANDWRITING"], "favorite": True, "updated_at": "2026-12-02"},
]


class FakeCloud(cloud.Cloud):
    def __init__(self):
        self.calls: list[tuple] = []

    def pages(self, ref):
        return {"count": 3}

    def _cli(self, *args, timeout=180):
        self.calls.append(args)
        if args[:2] == ("notes", "list"):
            folder = args[args.index("--folder") + 1] if "--folder" in args else None
            return {"items": [n for n in NOTES if folder is None or (folder == "unfiled") == (n["folder"] is None)]}
        if args[:2] == ("notes", "get"):
            if "text" in args:
                return {"content": "T\n\n- Folder:x\n\nlatch SR notes"}
            return {"id": "n1", "title": "Unit 11 latch notes"}
        if args[:2] == ("files", "export"):
            out = args[args.index("--out") + 1]
            d = pymupdf.open()
            d.new_page().insert_text((72, 72), "SR latch and D latch")
            d.save(f"{out}/src.pdf")
            return {"exports": [{"files": [f"{out}/src.pdf"]}]}
        if args[:2] == ("folders", "list"):
            return {"items": [{"path": "微積分2", "notes": 1}]}
        return {}


class FakeCourse:
    def search(self, q, k=4):
        self.q = q
        return {"retrieval": ["bm25"], "hits": [{"source": "unit11.pdf", "page": 3, "unit": 11, "title": "Latches", "text": "SR latch"}]}


def _call(name, args, i="c"):
    return ToolCall(i, name, json.dumps(args))


def _reg(tmp_path, launch=None):
    fc, course = FakeCloud(), FakeCourse()
    return fc, course, build_tools(Library(fc), course, MemoryStore(tmp_path / "m.json"), launch)


def test_overview_counts_unfiled_and_folders(tmp_path):
    fc, _, reg = _reg(tmp_path)
    r = reg.call("library_overview", "{}")
    assert r.ok and r.data["notes"] == 2 and r.data["unfiled"] == 1 and r.data["favorites"] == 1
    assert r.data["folders"] == [{"path": "微積分2", "notes": 1}]


def test_match_course_searches_with_title_and_pdf_text(tmp_path):
    _, course, reg = _reg(tmp_path)
    r = reg.call("match_course", json.dumps({"note": "n1"}))
    assert r.ok and r.data["had_text"] and r.data["hits"][0]["unit"] == 11
    assert "Unit 11 latch notes" in course.q and "SR latch and D latch" in course.q


def test_bulk_move_and_trash_need_confirmation(tmp_path):
    fc, _, reg = _reg(tmp_path)
    few = json.dumps({"moves": [{"note": "n1", "folder": "A"}]})
    assert reg.call("move_notes", few).ok and ("notes", "move", "n1", "A") in fc.calls
    many = json.dumps({"moves": [{"note": f"n{i}", "folder": "A"} for i in range(6)]})
    assert not reg.call("move_notes", many).ok  # no confirm callback: declined
    asked = []
    ok = reg.call("move_notes", many, confirm=lambda n, a, d: asked.append(d) or True)
    assert ok.ok and ok.data["moved"] == 6 and "move 6 notes" in asked[0]
    assert not reg.call("trash_note", json.dumps({"note": "n1"})).ok
    assert reg.call("trash_note", json.dumps({"note": "n1"}), confirm=lambda *a: True).ok
    assert ("notes", "delete", "n1", "--yes") in fc.calls and not any("--permanent" in c for c in fc.calls)


def test_edit_in_studio_hands_off_after_confirmation(tmp_path):
    started = []
    _, _, reg = _reg(tmp_path, launch=lambda nid, ins: started.append((nid, ins)) or {"started": True})
    args = json.dumps({"note": "n1", "instruction": "write the answers"})
    assert not reg.call("edit_in_studio", args).ok and not started
    assert reg.call("edit_in_studio", args, confirm=lambda *a: True).ok and started == [("n1", "write the answers")]


def test_agent_organises_end_to_end(tmp_path):
    fc, _, reg = _reg(tmp_path)
    model = ScriptedModel(
        [
            AssistantTurn("", [_call("list_notes", {"folder": "unfiled"}, "a")]),
            AssistantTurn("", [_call("create_folder", {"title": "Unit 11"}, "b"), _call("move_note", {"note": "n1", "folder": "Unit 11"}, "c")]),
            AssistantTurn("filed n1 under Unit 11"),
        ]
    )
    res = Agent(model, reg, INSTRUCTIONS).run("file my unfiled notes")
    assert res.status == "done" and res.summary()["failed_calls"] == 0
    assert ("folders", "create", "Unit 11") in fc.calls and ("notes", "move", "n1", "Unit 11") in fc.calls


def test_unfiled_is_no_folder_not_a_folder(tmp_path):
    fc, _, reg = _reg(tmp_path)
    assert reg.call("move_note", json.dumps({"note": "n1", "folder": "unfiled"})).ok
    assert ("notes", "move", "n1") in fc.calls
    assert not reg.call("create_folder", json.dumps({"title": "Unfiled"})).ok
    assert not any(c[:2] == ("folders", "create") for c in fc.calls)
