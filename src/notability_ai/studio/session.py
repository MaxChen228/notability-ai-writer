"""A studio session: one live Document, one multi-turn agent conversation, and the event stream the UI follows.

The agent acts only through the tools below; every change to the paper is broadcast as an event, so the page
grows while the agent works. Long-running work (a user turn) runs on a worker thread; the UI can stop it, and
answers confirmations (publishing) through `resolve`.
"""

from __future__ import annotations

import json
import queue
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fitz

from ..agent.handwriting import LATEX_RULES, LINE_SCHEMA, drop_nulls, nbw
from ..agent.loop import Agent
from ..agent.memory import MemoryStore
from ..agent.tools import ToolRegistry, Visual, params
from ..agent.trace import Trace
from ..paths import AGENT_DATA, DEFAULT_FOLDER, SCRIPTS, STUDIO_DATA
from .document import Document

OCR_BIN = SCRIPTS / "vision_ocr"

INSTRUCTIONS = f"""\
You write on a live sheet of paper in THIS user's own handwriting (their Apple Pencil glyph card, laid out with
their measured spacing habits). The user sees the paper on the left and chats with you on the right; every
`write` appears on the paper immediately, stroke by stroke. You act only through tools and never claim a result
a tool did not return.

- You can SEE the paper: view_page shows you a page image. At the start, and whenever the user mentions the
  paper or uploads something, call read_document (structure, zones, block ids), then view_page the relevant
  pages to read questions, diagrams and handwriting. read_upload's text is only an index for exact strings.
- write(lines, page?, region?) lays LaTeX lines into a region (pt, origin top-left). Default: below the last
  writing on the last page. Write in natural chunks (a step or a short paragraph, 1-6 lines per call) so the
  user watches it grow. On a worksheet page, put each answer in the zone under its question (read_document
  lists zones with the text above them); pass that zone as region.
- After writing on a page, view_page it (zoom into the region if small) and check: overlaps with printed text
  or other writing, wrong place, cramped or crooked layout, wrong content. Fix by erasing the block and writing
  it again with a better region. Check once more after a fix; do not loop more than twice per block.
- If the result has not_written, add_page and write the rest there. If warn.missing is set, erase that block
  and write it again without the glyph (say what was left out). shrunk = line too long: split it.
- To correct something, erase only the affected block and rewrite it. Do not erase the user's other work.
- export makes a .ntb file. publish puts the paper into Notability: only when the user asks (they confirm).
- Think out loud, briefly: with every tool call, say in one short sentence (<= 15 words, the user's language)
  what you are about to do and why, e.g. "Question 3 gives the legs only in the figure; zooming in." The user
  watches you work; this line is how they follow your reasoning. Do the work instead of describing it. Finish every turn with one short line in the user's language saying
  what you wrote and where. Chat text is plain text: no LaTeX, no markdown (write c = 5, sin θ = 3/5).

{LATEX_RULES}

Memory: remember durable preferences and corrections (not task content).
"""


def _ocr(images: list[Path]) -> list[str]:
    """On-device Apple Vision OCR (scripts/vision_ocr); one text per image, in order."""
    if not images:
        return []
    with tempfile.TemporaryDirectory() as td:
        lst, out = Path(td) / "list.txt", Path(td) / "out.jsonl"
        lst.write_text("\n".join(str(p) for p in images), encoding="utf-8")
        subprocess.run([str(OCR_BIN), str(lst), str(out)], capture_output=True, timeout=300, check=False)
        got = {}
        if out.exists():
            for ln in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(ln)
                got[r["file"]] = r["text"]
    return [got.get(str(p), "") for p in images]


class Studio:
    def __init__(self, name: str, model_factory: Callable[[], Any], root: Path = STUDIO_DATA, memory_path: Path | None = None):
        self.dir = root / name
        self.doc = Document(self.dir)
        self.memory = MemoryStore(memory_path or AGENT_DATA / "memory.json")
        self._subs: list[queue.Queue] = []
        self._subs_lock = threading.Lock()
        self.chat: list[dict[str, Any]] = self._load_chat()
        self._pending: dict[str, list[Any]] = {}  # confirm id -> [Event, answer]
        self._notes: list[str] = []  # things the user did on the paper, told to the agent with the next message
        self.stop = threading.Event()
        self.busy = False
        self.agent = Agent(
            model=model_factory(),
            tools=self._tools(),
            instructions=INSTRUCTIONS,
            memory=self.memory,
            max_steps=40,
            confirm=self._confirm,
            trace=Trace(self.dir / "trace.jsonl"),
            on_event=self._on_agent,
        )
        self.conv = self.agent.conversation()
        if hasattr(self.agent.model, "on_thinking"):  # stream the reasoning summary to the UI as it is produced
            self.agent.model.on_thinking = lambda d: self.emit({"type": "think", "delta": d})
        saved = self.dir / "conversation.json"
        if saved.exists():  # continue where the last server run stopped (with today's system prompt)
            self.conv.messages[1:] = json.loads(saved.read_text(encoding="utf-8"))[1:]

    # ------------------------------------------------------------------ events
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._subs_lock:
            self._subs.append(q)
        q.put(
            {
                "type": "state",
                "doc": self.doc.ui_state(),
                "chat": self.chat,
                "busy": self.busy,
                "confirm": [{"id": k, "detail": v[2]} for k, v in self._pending.items()],
            }
        )
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._subs_lock:
            if q in self._subs:
                self._subs.remove(q)

    def emit(self, ev: dict[str, Any]) -> None:
        with self._subs_lock:
            subs = list(self._subs)
        for q in subs:
            q.put(ev)

    def _say(self, role: str, text: str, **extra: Any) -> None:
        item = {"role": role, "text": text, **extra}
        self.chat.append(item)
        tmp = self.dir / "chat.json.tmp"
        tmp.write_text(json.dumps(self.chat, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "chat.json")
        self.emit({"type": "chat", "item": item})

    def _load_chat(self) -> list[dict[str, Any]]:
        p = self.dir / "chat.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def _on_agent(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "model_call":
            self.emit({"type": "agent", "state": "thinking"})
        elif kind == "turn":
            if data.get("reasoning"):
                self._say("thought", data["reasoning"])
            if data.get("content"):  # with tool calls it is the agent thinking out loud; without, its answer
                self._say("plan" if data.get("calls") else "agent", data["content"])
            if data.get("calls"):
                self.emit({"type": "agent", "state": "acting", "tools": [c["name"] for c in data["calls"]]})
        elif kind == "tool":
            self._say("tool", _summary(data["name"], data.get("arguments"), data.get("result", "")), ok=data["ok"])

    # ------------------------------------------------------------------ user actions
    def send(self, text: str) -> bool:
        """Start a user turn on a worker thread; False if one is already running."""
        if self.busy:
            return False
        self.busy = True
        self.stop.clear()
        self._say("user", text)
        self.emit({"type": "busy", "busy": True})
        notes, self._notes = self._notes, []
        prompt = ("\n".join(f"[{n}]" for n in notes) + "\n" + text) if notes else text

        def work() -> None:
            try:
                res = self.conv.send(prompt, stop=self.stop)
                if res.status == "stopped":
                    self._say("system", "stopped")
                elif res.status not in ("done",):
                    self._say("system", f"{res.status}: {res.answer}"[:300])
            except Exception as e:  # API/network failure: report, keep the session usable
                self._say("system", f"error: {type(e).__name__}: {str(e)[:300]}")
            finally:
                self.emit({"type": "agent", "state": "idle"})
                tmp = self.dir / "conversation.json.tmp"
                tmp.write_text(json.dumps(self.conv.messages, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.dir / "conversation.json")
                self.busy = False
                self.emit({"type": "busy", "busy": False})

        threading.Thread(target=work, daemon=True).start()
        return True

    def halt(self) -> None:
        self.stop.set()
        for k in list(self._pending):
            self.resolve(k, False)

    def upload(self, name: str, data: bytes) -> dict[str, Any]:
        r = self.doc.add_upload(name, data)
        pages = f", pages {r['first_page'] + 1}-{r['first_page'] + r['pages_added']}" if r["pages_added"] else ""
        self._notes.append(f"the user uploaded {r['file']}{pages}")
        self._say("system", f"uploaded {r['file']}{pages}")
        self.emit({"type": "doc", "doc": self.doc.ui_state()})
        return r

    def add_page(self) -> int:
        i = self.doc.add_page()
        self._notes.append(f"the user added a blank page {i + 1}")
        self.emit({"type": "doc", "doc": self.doc.ui_state()})
        return i

    def edit(self, op: str, **kw: Any) -> Any:
        """A change the user made on the paper (not through the agent). The agent hears about it with the next
        message, so its picture of the paper stays right."""
        d = self.doc
        if op == "erase":
            b = d.erase(kw["block"])
            note = f"the user erased block {b.id} (page {b.page + 1})"
        elif op == "move":
            b = d.move(kw["block"], float(kw["dx"]), float(kw["dy"]))
            note = f"the user moved block {b.id} on page {b.page + 1} to bbox {[round(v) for v in b.bbox]}"
        elif op == "undo":
            if not d.undo():
                return {"undone": False}
            note = "the user undid the last change on the paper"
        elif op == "delete_page":
            d.delete_page(int(kw["page"]))
            note = f"the user deleted page {int(kw['page']) + 1} (later pages moved up)"
        elif op == "title":
            note = f"the user renamed the note to {d.set_title(str(kw['title']))!r}"
        else:
            raise ValueError(f"unknown edit {op!r}")
        self._notes.append(note)
        self.emit({"type": "doc", "doc": d.ui_state()})
        return {"ok": True}

    # ------------------------------------------------------------------ confirmation (publishing)
    def _confirm(self, name: str, args: dict[str, Any], detail: str) -> bool:
        cid = uuid.uuid4().hex[:8]
        ev = threading.Event()
        self._pending[cid] = [ev, False, detail]
        self.emit({"type": "confirm", "id": cid, "detail": detail})
        ev.wait(timeout=900)
        ok = bool(self._pending.pop(cid, [None, False])[1])
        self.emit({"type": "confirm_done", "id": cid, "ok": ok})
        return ok

    def resolve(self, cid: str, ok: bool) -> None:
        p = self._pending.get(cid)
        if p:
            p[1] = ok
            p[0].set()

    # ------------------------------------------------------------------ tools
    def _tools(self) -> ToolRegistry:
        reg = ToolRegistry()
        doc = self.doc

        @reg.tool(
            "The paper now: pages (kind, size, PDF text excerpt, answer zones with the text above them, "
            "free_from_y), handwriting blocks (id, page, bbox, lines) and uploaded files."
        )
        def read_document() -> Any:
            return doc.describe()

        @reg.tool(
            "LOOK at a page: renders it as the user sees it (uploaded background + handwriting, block ids in "
            "small gray) and shows you the image. Use it to read uploaded questions/diagrams and to check your "
            "writing after each write. region [x0,y0,x1,y1] pt zooms in on part of the page.",
            params(["page"], page={"type": "integer", "description": "0-based page"}, region={"type": "array", "items": {"type": "number"}}),
        )
        def view_page(page: int, region: list[float] | None = None) -> Any:
            if not 0 <= page < len(doc.pages):
                raise ValueError(f"page {page} out of range (0..{len(doc.pages) - 1})")
            p = doc.pages[page]
            self.emit({"type": "look", "page": page, "region": [float(v) for v in region] if region else [0, 0, p.w, p.h]})
            where = f"page {page}" + (f" region {[round(v) for v in region]}" if region else "")
            return Visual({"page": page, "size_pt": [round(p.w), round(p.h)], "shown": where}, [(where, doc.render_png(page, region))])

        @reg.tool(
            "Text of an uploaded file (PDF text layer, OCR for scans/photos): an index for exact strings and "
            "numbers; view_page is how you actually see a page.",
            params(["file"], file={"type": "string"}, pages={"type": "array", "items": {"type": "integer"}, "description": "0-based pages of that file"}),
        )
        def read_upload(file: str, pages: list[int] | None = None) -> Any:
            return self._read_upload(file, pages)

        @reg.tool(
            "Write LaTeX lines in the user's handwriting. Default region: below the last writing on the last page. "
            "Returns block id, bbox, lines not written (no room), warnings.",
            params(
                ["lines"],
                lines={"type": "array", "items": LINE_SCHEMA, "minItems": 1},
                page={"type": "integer", "description": "0-based page"},
                region={"type": "array", "items": {"type": "number"}, "description": "[x0,y0,x1,y1] pt"},
            ),
        )
        def write(lines: list[Any], page: int | None = None, region: list[float] | None = None) -> Any:
            blk, rep = doc.write(drop_nulls(lines), page, region)
            self.emit({"type": "block", "block": doc.ui_block(blk)})
            return rep

        @reg.tool("Erase one handwriting block.", params(["block"], block={"type": "string"}))
        def erase(block: str) -> Any:
            b = doc.erase(block)
            self.emit({"type": "erase", "id": b.id, "page": b.page, "bbox": b.bbox})
            return {"erased": b.id, "page": b.page}

        @reg.tool(
            "Move a handwriting block by (dx, dy) pt, optionally to another page - cheaper than erase + rewrite when only the position is wrong.",
            params(["block", "dx", "dy"], block={"type": "string"}, dx={"type": "number"}, dy={"type": "number"}, page={"type": "integer"}),
        )
        def move(block: str, dx: float, dy: float, page: int | None = None) -> Any:
            b = doc.move(block, dx, dy, page)
            self.emit({"type": "doc", "doc": doc.ui_state()})
            return {"moved": b.id, "page": b.page, "bbox": [round(v) for v in b.bbox]}

        @reg.tool("Add a blank page (after `after`, default at the end). Returns its index.", params(after={"type": "integer"}, grid={"type": "boolean"}))
        def add_page(after: int | None = None, grid: bool = False) -> Any:
            i = doc.add_page(after, grid)
            self.emit({"type": "doc", "doc": doc.ui_state()})
            return {"page": i, "pages": len(doc.pages)}

        @reg.tool("Set the note title (used by export/publish).", params(["title"], title={"type": "string"}))
        def set_title(title: str) -> Any:
            doc.set_title(title)
            self.emit({"type": "doc", "doc": doc.ui_state()})
            return {"title": doc.title}

        @reg.tool("Export the paper as a Notability .ntb file (local; nothing is uploaded).")
        def export() -> Any:
            return doc.export_ntb(self.dir / "export" / f"{safe_name(doc.title)}.ntb")

        def _pub_detail(folder: str | None = None) -> str:
            folder = folder or DEFAULT_FOLDER
            out = doc.export_ntb(self.dir / "export" / f"{safe_name(doc.title)}.ntb")  # local file only
            try:
                old = nbw("publish", "--dry", out["ntb"], "--title", doc.title, "--folder", folder).get("would_trash", [])
            except Exception:  # Notability CLI unavailable: the question is still meaningful without the count
                old = []
            extra = f"; replaces {len(old)} older note(s) with that title" if old else ""
            return f"Put '{doc.title}' ({len(doc.pages)} pages) into Notability folder '{folder}'{extra}?"

        @reg.tool(
            "Put the paper into Notability (asks the user first). Exports, then imports into the folder; "
            "an older note with the same title is moved to the trash.",
            params(folder={"type": "string"}),
            confirm=True,
            describe=_pub_detail,
        )
        def publish(folder: str | None = None) -> Any:
            out = doc.export_ntb(self.dir / "export" / f"{safe_name(doc.title)}.ntb")
            return nbw("publish", out["ntb"], "--title", doc.title, "--folder", folder or DEFAULT_FOLDER)

        @reg.tool(
            "Remember a durable fact about the user (preference, correction).",
            params(["key", "value"], key={"type": "string"}, value={"description": "any JSON value"}, source={"type": "string"}),
        )
        def remember(key: str, value: Any, source: str = "") -> Any:
            return self.memory.remember(key, value, source)

        @reg.tool("Delete a remembered fact.", params(["key"], key={"type": "string"}))
        def forget(key: str) -> Any:
            return self.memory.forget(key)

        return reg

    def _read_upload(self, file: str, pages: list[int] | None) -> dict[str, Any]:

        path = self.dir / "uploads" / Path(file).name
        if not path.exists():
            raise FileNotFoundError(f"no upload {file!r}; uploads: {self.doc.uploads}")
        suf = path.suffix.lower()
        if suf in (".txt", ".md", ".tex", ".csv", ".json"):
            return {"file": file, "text": path.read_text(encoding="utf-8", errors="replace")[:12000]}
        if suf != ".pdf":
            return {"file": file, "ocr": True, "text": _ocr([path])[0]}
        out = []
        pdf = fitz.open(str(path))
        sel = pages if pages else list(range(len(pdf)))
        scans: list[int] = []
        for i in sel:
            t = pdf[i].get_text().strip()
            out.append({"page": i, "text": t})
            if len(t) < 20:
                scans.append(len(out) - 1)
        if scans:
            cache = self.dir / "ocr"
            cache.mkdir(exist_ok=True)
            imgs = []
            for k in scans:
                png = cache / f"{path.name}.{out[k]['page']}.png"
                if not png.exists():
                    pdf[out[k]["page"]].get_pixmap(dpi=200).save(str(png))
                imgs.append(png)
            for k, t in zip(scans, _ocr(imgs)):
                out[k].update(text=t, ocr=True)
        total, kept = 0, []
        for o in out:
            total += len(o["text"])
            if total > 12000:
                o["text"] = o["text"][: max(0, 12000 - (total - len(o["text"])))] + " ...(truncated)"
                kept.append(o)
                break
            kept.append(o)
        return {"file": file, "pages": kept}


def safe_name(title: str) -> str:
    return "".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip() or "note"


def _summary(name: str, args: Any, result: str) -> str:
    """One quiet line for the chat: what a tool call did."""
    args = args if isinstance(args, dict) else {}
    try:
        r = json.loads(result).get("result") or {}
    except (json.JSONDecodeError, AttributeError):
        r = {}
    if name == "write":
        n = len(args.get("lines") or [])
        p = r.get("page") if isinstance(r, dict) else None
        return f"write {n} line{'s' * (n != 1)}" + (f" · p{p + 1}" if p is not None else "")
    if name == "read_upload":
        return f"read {args.get('file', '')}"
    if name == "view_page":
        return f"look p{args.get('page', 0) + 1}" + (" (zoom)" if args.get("region") else "")
    if name == "erase":
        return f"erase {args.get('block', '')}"
    return name.replace("_", " ")
