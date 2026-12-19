"""The account's library through the `notability` CLI: one method per remote action, compact results.

Refs: every method takes a note/folder ref the CLI understands (id, id prefix >= 6, exact title, or
`folder/path/title`). The CLI client is `Cloud` (shared with the edit layer), so tests stand in for it by
replacing `Cloud._cli`.
"""

from __future__ import annotations

import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import fitz

from notability_ai.cloud import Cloud, CloudError

UNFILED = {"", "unfiled", "(unfiled)", "none", "null", "root"}  # spellings of "no folder"; a real folder may not use them
NOTE_KEYS = ("id", "title", "folder", "updated_at", "favorite", "content", "shared")


def _slim(n: dict) -> dict:
    out = {k: n.get(k) for k in NOTE_KEYS}
    out["content"] = ",".join(n.get("content") or []) or None  # HANDWRITING,PDF,...
    return {k: v for k, v in out.items() if v not in (None, False)}


_COPY_SUFFIX = re.compile(r"(\s*-\s*copy|\s+copy|副本)+$", re.I)
_PAREN_NUMBER = re.compile(r"\s*\(\d+\)\s*$")
_GENERIC_TITLES = {"", "untitled", "未命名", "new note", "無標題"}


def _norm_title(title: str) -> str:
    """Titles equal up to case, punctuation, spacing and a trailing 'copy' are the same note name.
    A trailing '(N)' is NOT stripped here: it is usually a volume/date ('Exam3 (0509)'), and only counts
    as a copy number when the bare title also exists (see duplicates())."""
    t = _COPY_SUFFIX.sub("", (title or "").strip())
    return re.sub(r"[^\w一-鿿]+", "", t.lower(), flags=re.UNICODE)


def _title_tokens(title: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+|[一-鿿]", (title or "").lower()))


class Library:
    def __init__(self, cloud: Cloud | None = None):
        self.cloud = cloud or Cloud()

    def cli(self, *args: str, timeout: int = 180) -> Any:
        return self.cloud._cli(*args, timeout=timeout)

    # ---- read ----
    def notes(
        self, folder: str | None = None, sort: str = "updated", type: str | None = None, favorites: bool = False, limit: int = 30, asc: bool = False
    ) -> dict:
        args = ["notes", "list", "--sort", sort, "--limit", str(limit)]
        if folder:
            args += ["--folder", folder]
        if type:
            args += ["--type", type]
        if favorites:
            args.append("--favorites")
        if asc:
            args.append("--asc")
        items = self.cli(*args).get("items", [])
        return {"count": len(items), "notes": [_slim(n) for n in items]}

    def search(self, query: str, limit: int = 20) -> dict:
        items = self.cli("notes", "search", query, "--limit", str(limit)).get("items", [])
        return {"count": len(items), "notes": [_slim(n) for n in items]}

    def folders(self, parent: str | None = None) -> list[dict]:
        rows = self.cli("folders", "list", "--limit", "0", *(["--parent", parent] if parent else [])).get("items", [])
        return [{"path": f["path"], "notes": f.get("notes", 0)} for f in rows]

    def overview(self) -> dict:
        items = self.cli("notes", "list", "--limit", "0").get("items", [])
        by_folder = Counter(n.get("folder") or "(unfiled)" for n in items)
        types = Counter(t for n in items for t in (n.get("content") or []))
        return {
            "notes": len(items),
            "unfiled": by_folder.get("(unfiled)", 0),
            "types": dict(types),
            "folders": self.folders(),
            "favorites": sum(bool(n.get("favorite")) for n in items),
            "shared": sum(bool(n.get("shared")) for n in items),
        }

    def info(self, ref: str) -> dict:
        got = self.cli("notes", "get", ref, "--no-learn")
        meta = {k: got.get(k) for k in ("id", "title", "folder", "created_at", "updated_at", "content", "favorite", "shared", "pages") if k in got}
        return meta or got

    def text(self, ref: str, max_chars: int = 4000, pdf_pages: int = 6) -> dict:
        """Typed text plus the text of the imported source PDF. Handwriting is vector ink: not text, view the page."""
        typed = self.cli("notes", "get", ref, "--as", "text", "--no-learn").get("content", "")
        body = typed.split("\n\n", 2)[-1] if typed.count("\n\n") >= 2 else typed  # drop the title/metadata header
        out: dict[str, Any] = {"typed_text": body[:max_chars], "handwriting_note": "ink is not text: use view_note_page to read handwriting"}
        with tempfile.TemporaryDirectory() as d:
            ex = self.cli("files", "export", ref, "--to", "source-pdf", "--out", d)["exports"][0]
            files = ex.get("files") or []
            if files:
                p = Path(files[0]) if Path(files[0]).is_absolute() else Path(d) / Path(files[0]).name
                with fitz.open(p) as pdf:
                    out["pdf_pages"] = pdf.page_count
                    out["pdf_text"] = "\n".join(pdf[i].get_text() for i in range(min(pdf_pages, pdf.page_count)))[:max_chars]
        return out

    def page_png(self, ref: str, page: int = 1, scale: float = 1.2) -> tuple[bytes, int]:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "page.png"
            res = self.cli("files", "render", ref, "--page", str(page), "--scale", str(scale), "--no-label", "--out", str(out))
            if not out.exists():
                raise CloudError("the page could not be rendered")
            return out.read_bytes(), res.get("pages", 0)

    def duplicates(self) -> dict:
        """Same-name notes (exact after normalising case/punct/copy-suffixes), near-identical titles
        (token Jaccard >= 0.8), and notes still carrying a generic title. Read-only: deciding which
        copy to keep is the user's (or a confirmed rename/trash after they name the keeper)."""
        items = self.cli("notes", "list", "--limit", "0").get("items", [])

        def slim(n: dict) -> dict:
            return {k: n.get(k) for k in ("id", "title", "folder", "updated_at") if n.get(k) is not None}

        by_norm: dict[str, list[dict]] = defaultdict(list)
        for n in items:
            if _norm_title(n.get("title")):
                by_norm[_norm_title(n.get("title"))].append(n)
        # Finder-style copies: 'Title (2)' joins 'Title' only when the bare title exists as its own note;
        # otherwise '(0509)' / '(1)' are dates/volumes and the notes stay separate.
        for n in items:
            m = _PAREN_NUMBER.search(n.get("title") or "")
            if m:
                base = _norm_title((n.get("title") or "")[: m.start()])
                if base and base in by_norm and n not in by_norm[base]:
                    by_norm[base].append(n)
                    by_norm[_norm_title(n.get("title"))].remove(n)
        exact = [{"titles": sorted({n.get("title") for n in g}), "notes": [slim(n) for n in g]} for g in by_norm.values() if len(g) > 1]
        grouped = {n["id"] for g in exact for n in g["notes"]}
        toks = {n["id"]: _title_tokens(n.get("title")) for n in items if n.get("id") not in grouped}
        ids = [i for i, t in toks.items() if t]
        similar = []
        for x, a in enumerate(ids):
            for b in ids[x + 1 :]:
                j = len(toks[a] & toks[b]) / len(toks[a] | toks[b])
                if j >= 0.8:
                    similar.append({"jaccard": round(j, 2), "a": a, "b": b})
        by_id = {n.get("id"): n for n in items}
        for s in similar:
            s["titles"] = [by_id[s["a"]].get("title"), by_id[s["b"]].get("title")]
        similar.sort(key=lambda s: -s["jaccard"])
        return {
            "notes_scanned": len(items),
            "exact_groups": len(exact),
            "duplicates": exact,
            "similar_pairs": similar[:50],
            "generic_titles": [slim(n) for n in items if (n.get("title") or "").strip().lower() in _GENERIC_TITLES],
        }

    def study(self, ref: str) -> dict:
        mats = self.cli("learn", "materials", ref)
        return {"note": mats.get("title"), "study_materials": mats.get("study_materials")}

    def share(self, ref: str) -> dict:
        s = self.cli("share", "status", ref)
        return {
            "title": s.get("title"),
            "link": s.get("link"),
            "collaborators": [u.get("email") for u in s.get("users", []) if u.get("accessLevel") != "OWNER"],
        }

    # ---- change ----
    def move(self, ref: str, folder: str | None) -> dict:
        folder = None if folder is None or folder.strip().lower() in UNFILED else folder
        self.cli("notes", "move", ref, *([folder] if folder else []))
        return {"moved": ref, "to": folder or "(unfiled)"}

    def rename(self, ref: str, title: str) -> dict:
        self.cli("notes", "rename", ref, title)
        return {"renamed": ref, "to": title}

    def favorite(self, ref: str, on: bool = True) -> dict:
        self.cli("notes", "favorite", ref, *([] if on else ["--off"]))
        return {"note": ref, "favorite": on}

    def trash(self, ref: str) -> dict:
        self.cli("notes", "delete", ref, "--yes")  # to Recently Deleted; never --permanent
        return {"trashed": ref}

    def create_folder(self, title: str, parent: str | None = None) -> dict:
        if title.strip().lower() in UNFILED:
            raise ValueError(f"{title!r} is not a folder: unfiled notes simply have no folder (move_note without a folder)")
        parent = None if parent is None or parent.strip().lower() in UNFILED else parent
        self.cli("folders", "create", title, *(["--parent", parent] if parent else []))
        return {"created": title, "parent": parent}

    def rename_folder(self, ref: str, title: str) -> dict:
        self.cli("folders", "rename", ref, title)
        return {"renamed": ref, "to": title}

    def move_folder(self, ref: str, parent: str | None) -> dict:
        parent = None if parent is None or parent.strip().lower() in UNFILED else parent
        self.cli("folders", "move", ref, *([parent] if parent else ["--root"]))
        return {"moved": ref, "to": parent or "(top level)"}

    def generate_study(self, ref: str) -> dict:
        self.cli("learn", "generate", ref, "--wait", timeout=300)
        return self.study(ref)

    # ---- learn / chat (read side; generation and asking spend quota and are confirm-gated in tools.py) ----
    def summary(self, ref: str) -> dict:
        s = self.cli("learn", "summary", ref)
        return {"note": s.get("title"), "text": s.get("text") or "", "summaries": s.get("summaries") or []}

    def flashcards_due(self, ref: str | None = None) -> dict:
        r = self.cli("learn", "cards", "due", *(["--note", ref] if ref else []))
        return {"count": r.get("count", len(r.get("items") or [])), "cards": (r.get("items") or [])[:50]}

    def quizzes(self, ref: str | None = None, status: str = "all", limit: int = 20) -> dict:
        r = self.cli("learn", "quiz", "list", *(["--note", ref] if ref else []), "--status", status, "--limit", str(limit))
        keep = ("id", "noteId", "noteTitle", "mode", "numQuestions", "numAnswered", "numCorrect", "completedAt")
        return {
            "count": r.get("count", len(r.get("items") or [])),
            "quizzes": [{k: q.get(k) for k in keep if q.get(k) is not None} for q in (r.get("items") or [])],
        }

    def chat_threads(self, limit: int = 20) -> dict:
        r = self.cli("chat", "threads", "--limit", str(limit))
        return {"count": len(r.get("items") or []), "threads": r.get("items") or []}

    def chat_context(self, ref: str, max_chars: int = 3000) -> dict:
        """The text Notability AI would see for this note (typed / source-PDF / transcript), truncated."""
        c = self.cli("chat", "context", ref)
        sources = []
        for s in (c.get("data") or {}).get("sources") or []:
            sources.append({"source": s.get("source"), "content": (s.get("content") or "")[:max_chars]})
        return {"note": c.get("title"), "status": c.get("status"), "sources": sources}

    def ask(self, question: str, ref: str | None = None, thread: str | None = None) -> dict:
        r = self.cli("chat", "ask", question, *(["--note", ref] if ref else []), *(["--thread", thread] if thread else []), timeout=300)
        return {"thread": r.get("thread_id") or r.get("thread") or r.get("id"), "answer": r.get("answer") or r.get("text") or r.get("response") or ""}

    def revoke_share(self, ref: str) -> dict:
        self.cli("share", "revoke", ref)
        return {"revoked": ref}
