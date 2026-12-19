"""The manager agent's tools: the library (read / change / confirm-gated), course grounding, memory, and the
hand-off to the edit layer. Read tools never change anything; reversible changes run directly; anything that
spends quota, trashes, widens/ends sharing, or moves many notes at once asks the user first."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

from notability_ai.agent.memory import MemoryStore
from notability_ai.agent.tools import ToolRegistry, Visual, params
from notability_ai.course import CourseIndex
from notability_ai.manager.library import Library
from notability_ai.paths import ROOT

BULK_MOVE = 5  # moving more notes than this at once is shown to the user first
STR = {"type": "string"}


def _s(desc: str) -> dict:
    return {"type": "string", "description": desc}


NOTE = _s("note ref: id, id prefix (>=6 chars), exact title, or 'folder/path/title'")
FOLDER = _s("folder ref: id, path or title. For 'no folder' (unfiled) omit it or pass null; never create a folder for it")


def build_tools(lib: Library, course: CourseIndex | None, memory: MemoryStore, launch=None) -> ToolRegistry:
    reg = ToolRegistry()
    launch = launch or _launch_studio

    # ---- read ----
    @reg.tool("Library at a glance: note count, unfiled count, content types, every folder with its note count. Call first.")
    def library_overview() -> Any:
        return lib.overview()

    @reg.tool(
        "List notes, newest first by default. folder 'unfiled' = notes without a folder.",
        params(
            folder=_s("folder id/path/title, or 'unfiled'"),
            sort={"type": "string", "enum": ["updated", "created", "opened", "title"]},
            type={"type": "string", "enum": ["HANDWRITING", "TEXT", "PDF", "RECORDING", "IMAGE"]},
            favorites={"type": "boolean"},
            asc={"type": "boolean"},
            limit={"type": "integer", "description": "default 30, max 200"},
        ),
    )
    def list_notes(folder=None, sort="updated", type=None, favorites=False, asc=False, limit=30) -> Any:
        return lib.notes(folder, sort, type, favorites, min(limit, 200), asc)

    @reg.tool("Search note titles (and indexed text).", params(["query"], query=STR, limit={"type": "integer"}))
    def search_notes(query, limit=20) -> Any:
        return lib.search(query, min(limit, 100))

    @reg.tool("Folders (path + note count); parent limits it to that folder's children.", params(parent=FOLDER))
    def list_folders(parent=None) -> Any:
        return lib.folders(parent)

    @reg.tool("One note's metadata and page count.", params(["note"], note=NOTE))
    def get_note(note) -> Any:
        return lib.info(note) | {"pages": lib.cloud.pages(note).get("count")}

    @reg.tool(
        "A note's typed text and the text of its imported source PDF (first pages). Handwriting is NOT text here: for handwritten notes use view_note_page.",
        params(["note"], note=NOTE, max_chars={"type": "integer"}),
    )
    def read_note_text(note, max_chars=3000) -> Any:
        return lib.text(note, min(max_chars, 8000))

    @reg.tool("Look at one page of a note as an image (handwriting, diagrams, PDF pages).", params(["note"], note=NOTE, page={"type": "integer"}))
    def view_note_page(note, page=1) -> Any:
        png, pages = lib.page_png(note, page)
        return Visual({"note": note, "page": page, "pages": pages}, [(f"{note} p{page}/{pages}", png)])

    @reg.tool("Study status of a note (AI summary / quizzes / flashcards generated or not).", params(["note"], note=NOTE))
    def study_status(note) -> Any:
        return lib.study(note)

    @reg.tool("Who can see a note: link scope and collaborators.", params(["note"], note=NOTE))
    def share_status(note) -> Any:
        return lib.share(note)

    @reg.tool(
        "Find duplicate / near-duplicate note titles and notes with generic titles ('untitled'...). Read-only: "
        "report the groups; which copy to keep is the user's call.",
    )
    def find_duplicates() -> Any:
        return lib.duplicates()

    @reg.tool("The AI summary already generated for a note (empty text = none generated yet; generate_study makes one).", params(["note"], note=NOTE))
    def read_summary(note) -> Any:
        return lib.summary(note)

    @reg.tool("Flashcards due for review (all notes, or one note).", params(note=NOTE))
    def flashcards_due(note=None) -> Any:
        return lib.flashcards_due(note)

    @reg.tool("Quiz sessions (all, or one note's; status all/active/completed).", params(note=NOTE, status=_s("all | active | completed")))
    def list_quizzes(note=None, status="all") -> Any:
        return lib.quizzes(note, status)

    @reg.tool("List Notability AI chat threads.", params(limit={"type": "integer"}))
    def chat_threads(limit=20) -> Any:
        return lib.chat_threads(limit)

    @reg.tool(
        "The text Notability AI sees for a note (typed + source-PDF + transcript), truncated.", params(["note"], note=NOTE, max_chars={"type": "integer"})
    )
    def chat_context(note, max_chars=3000) -> Any:
        return lib.chat_context(note, min(max_chars, 8000))

    # ---- course grounding ----
    @reg.tool(
        "Search the indexed course material (lecture slides): which unit/page covers a topic. Use it to decide which course/week a note "
        "belongs to, and to cite sources. Hits carry bm25/cosine scores; empty hits (with a 'nothing matches' note) mean no match - say so.",
        params(["query"], query=STR, k={"type": "integer"}),
    )
    def search_course(query, k=4) -> Any:
        if course is None:
            raise RuntimeError("no course material indexed (nbw course-add <pdf>...)")
        res = course.search(query, k)
        for h in res["hits"]:
            h["text"] = h["text"][:400]
        return res

    @reg.tool(
        "Match a note to the course material from its title and readable text (typed / source PDF): returns the best-matching units. "
        "Handwritten-only notes have no text: view_note_page first, then search_course with what you read.",
        params(["note"], note=NOTE),
    )
    def match_course(note) -> Any:
        if course is None:
            raise RuntimeError("no course material indexed (nbw course-add <pdf>...)")
        info = lib.info(note)
        t = lib.text(note, 1500, pdf_pages=3)
        body = (t.get("pdf_text") or "") + " " + (t.get("typed_text") or "")
        query = f"{info.get('title', '')} {body}".strip()[:800]
        res = course.search(query, 3)
        for h in res["hits"]:
            h["text"] = h["text"][:200]
        return {"note": info.get("title"), "had_text": bool(body.strip()), **res}

    # ---- reversible changes ----
    @reg.tool("Move a note to a folder (omit folder = unfiled).", params(["note"], note=NOTE, folder=FOLDER))
    def move_note(note, folder=None) -> Any:
        return lib.move(note, folder)

    def _plan(moves: list[dict]) -> str:
        return (
            f"move {len(moves)} notes: "
            + "; ".join(f"{m['note']} -> {m.get('folder') or '(unfiled)'}" for m in moves[:12])
            + (" ..." if len(moves) > 12 else "")
        )

    @reg.tool(
        "Move many notes at once (each {note, folder}); more than 5 asks the user first. Creating the destination folders first is your job.",
        params(
            ["moves"],
            moves={"type": "array", "items": {"type": "object", "properties": {"note": STR, "folder": STR}, "required": ["note"]}},
        ),
        confirm=lambda a: len(a["moves"]) > BULK_MOVE,
        describe=lambda moves: _plan(moves),
    )
    def move_notes(moves) -> Any:
        done, failed = [], []
        for m in moves:
            try:
                done.append(lib.move(m["note"], m.get("folder")))
            except Exception as e:  # keep going: report which ones did not move
                failed.append({"note": m["note"], "error": str(e)[:160]})
        return {"moved": len(done), "failed": failed}

    @reg.tool("Rename a note.", params(["note", "title"], note=NOTE, title=STR))
    def rename_note(note, title) -> Any:
        return lib.rename(note, title)

    @reg.tool("Star or unstar a note.", params(["note"], note=NOTE, on={"type": "boolean"}))
    def favorite_note(note, on=True) -> Any:
        return lib.favorite(note, on)

    @reg.tool("Create a folder (optionally inside parent).", params(["title"], title=STR, parent=FOLDER))
    def create_folder(title, parent=None) -> Any:
        return lib.create_folder(title, parent)

    @reg.tool("Rename a folder.", params(["folder", "title"], folder=FOLDER, title=STR))
    def rename_folder(folder, title) -> Any:
        return lib.rename_folder(folder, title)

    @reg.tool("Move a folder under another folder (omit parent = top level).", params(["folder"], folder=FOLDER, parent=FOLDER))
    def move_folder(folder, parent=None) -> Any:
        return lib.move_folder(folder, parent)

    # ---- confirm-gated ----
    @reg.tool("Move a note to Recently Deleted (recoverable there).", params(["note"], note=NOTE), confirm=True, describe=lambda note: f"trash note {note!r}")
    def trash_note(note) -> Any:
        return lib.trash(note)

    @reg.tool(
        "Generate Notability's AI summary + quizzes + flashcards for a note (spends account quota).",
        params(["note"], note=NOTE),
        confirm=True,
        describe=lambda note: f"generate study materials for {note!r} (uses AI quota)",
    )
    def generate_study(note) -> Any:
        return lib.generate_study(note)

    @reg.tool(
        "Ask Notability AI a question (optionally in the context of one note; thread continues a conversation). Uses AI quota.",
        params(["question"], question=STR, note=NOTE, thread=_s("thread id to continue (from a previous ask)")),
        confirm=True,
        describe=lambda question, note=None, thread=None: f"ask Notability AI{'' if not note else f' about {note!r}'}: {question[:80]} (uses AI quota)",
    )
    def ask_notability(question, note=None, thread=None) -> Any:
        return lib.ask(question, note, thread)

    @reg.tool("Turn the share link of a note off.", params(["note"], note=NOTE), confirm=True, describe=lambda note: f"stop sharing {note!r}")
    def revoke_share(note) -> Any:
        return lib.revoke_share(note)

    @reg.tool(
        "Hand a note to the edit layer: opens the studio with the note loaded, where the agent writes in the user's own handwriting / draws "
        "circuits and saves back into the same note (it asks again before saving). Use for 'write the answers into', 'fill in', 'draw'.",
        params(["note", "instruction"], note=NOTE, instruction=_s("what to do on the note, in the user's words")),
        confirm=True,
        describe=lambda note, instruction: f"open the studio on {note!r}: {instruction}",
    )
    def edit_in_studio(note, instruction) -> Any:
        return launch(lib.info(note)["id"], instruction)

    # ---- memory ----
    @reg.tool(
        "Remember a durable preference or rule of this user's library (e.g. 'folder.naming', 'course.week_folders'). Not task content.",
        params(["key", "value"], key=STR, value={}),
    )
    def remember(key, value) -> Any:
        return memory.remember(key, value, "manager")

    @reg.tool("Forget a remembered key.", params(["key"], key=STR))
    def forget(key) -> Any:
        return memory.forget(key)

    return reg


def _launch_studio(note_id: str, instruction: str) -> dict:
    """Start the studio (a local web app) on the note, detached, with the instruction as its first message."""
    cmd = [sys.executable, "-m", "notability_ai.cli", "studio", "--session", f"edit-{note_id[:8]}", "--note", note_id, "--say", instruction]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return {"started": True, "pid": p.pid, "cmd": json.dumps(cmd[2:], ensure_ascii=False), "note": "studio opens in the browser; the agent works there"}
