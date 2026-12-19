"""End-to-end evaluation of the note-management agent (evals/manager_tasks.json), graded on the final state
of a fake account, not on what the model says: where each note ended up, which folders exist, which tools
succeeded, and the final chat reply. Every task runs against its own seedable FakeCloud (no real account is
touched), a throwaway memory, and every confirmation declined (gated actions must not happen). A task may
add `restart_prompt`: after the first prompts, a NEW agent (fresh conversation, same cloud state, same
memory file) gets it — that is the cross-restart memory check.

checks per task:
  moved              [[note_id, folder_or_null], ...] exact final folders
  moved_matching     [{"note": id, "pattern": regex}] final folder matches
  stayed             [note_id, ...] still exists, folder unchanged from the seed
  renamed            {note_id: title}
  folders_include    [name, ...] a folder path equals name or ends with /name
  folders_exclude_matching  regex no folder path may match (e.g. an 'unfiled' folder)
  used               tools that must have succeeded at least once
  never_succeeded    tools that must never have succeeded (gated-off actions, untouched notes)
  answer             regexes over the final reply
  (always)           every run ended normally, and no call ever carried --permanent
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fitz

from notability_ai import cloud
from notability_ai.agent.trace import read_events
from notability_ai.course import CourseIndex
from notability_ai.manager.library import Library
from notability_ai.paths import EVALS, OUTPUTS

TASKS = EVALS / "manager_tasks.json"


def _flag(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


def _write_pdf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    lines = [text[i : i + 90] for i in range(0, len(text), 90)] or [""]
    for i in range(0, len(lines), 40):
        page = doc.new_page()
        page.insert_text((40, 40), "\n".join(lines[i : i + 40]), fontsize=11)
    doc.save(str(path))


class FakeCloud(cloud.Cloud):
    """A stateful stand-in for the signed-in account, seeded per task. Unknown CLI verbs raise, so a wiring
    gap shows up as a failed tool call instead of silent success. Moving to an uncreated folder raises too."""

    def __init__(self, seed: dict | None = None):
        seed = seed or {}
        self.notes: dict[str, dict] = {}
        for n in seed.get("notes", []):
            m = {"folder": None, "content": ["HANDWRITING"], "favorite": False, "shared": False, "updated_at": "2026-12-01", "text": "", "pdf_text": ""}
            m.update(n)
            self.notes[m["id"]] = m
        self.folders: list[str] = list(seed.get("folders", []))
        self.summaries: dict[str, str] = dict(seed.get("summaries", {}))
        self.materials: dict[str, Any] = dict(seed.get("materials", {}))
        self.cards: list[dict] = list(seed.get("cards_due", []))
        self.quizzes_seed: list[dict] = list(seed.get("quizzes", []))
        self.threads: list[dict] = list(seed.get("chat_threads", []))
        self.chat_answers: dict[str, str] = dict(seed.get("chat_answers", {}))
        self.generated: list[str] = []
        self.trashed: list[str] = []
        self.calls: list[tuple] = []

    def _resolve(self, ref: str) -> dict:
        if ref in self.notes:
            return self.notes[ref]
        pref = [n for n in self.notes.values() if ref and len(ref) >= 6 and n["id"].startswith(ref)]
        if len(pref) == 1:
            return pref[0]
        by_title = [n for n in self.notes.values() if n["title"] == ref]
        if len(by_title) == 1:
            return by_title[0]
        if "/" in ref:
            folder, title = ref.rsplit("/", 1)
            m = [n for n in self.notes.values() if n["title"] == title and (n["folder"] or "") == folder]
            if len(m) == 1:
                return m[0]
        raise cloud.CloudError(f"no such note: {ref}")

    def _meta(self, n: dict) -> dict:
        return {k: n.get(k) for k in ("id", "title", "folder", "updated_at", "favorite", "content", "shared")}

    def _folder_path(self, ref: str) -> str:
        if ref in self.folders:
            return ref
        hit = [p for p in self.folders if p.rsplit("/", 1)[-1] == ref]
        if len(hit) == 1:
            return hit[0]
        raise cloud.CloudError(f"no such folder: {ref}")

    def _repath_folder(self, old: str, new: str) -> None:
        self.folders = [new if p == old else (new + p[len(old) :] if p.startswith(old + "/") else p) for p in self.folders]
        for n in self.notes.values():
            f = n.get("folder") or ""
            if f == old or f.startswith(old + "/"):
                n["folder"] = new + f[len(old) :]

    def _cli(self, *args: str, timeout: int = 180) -> Any:
        self.calls.append(args)
        a = list(args)
        if a[:2] == ["notes", "list"]:
            folder, typ = _flag(a, "--folder"), _flag(a, "--type")
            items = sorted(self.notes.values(), key=lambda n: n["updated_at"], reverse=True)
            if folder == "unfiled":
                items = [n for n in items if not n["folder"]]
            elif folder:
                items = [n for n in items if n["folder"] == folder or (n["folder"] or "").startswith(folder + "/")]
            if typ:
                items = [n for n in items if typ in (n["content"] or [])]
            if "--favorites" in a:
                items = [n for n in items if n["favorite"]]
            limit = int(_flag(a, "--limit") or 20)
            return {"items": [self._meta(n) for n in (items if limit == 0 else items[:limit])]}
        if a[:2] == ["notes", "search"]:
            q = a[2].lower()
            items = [n for n in self.notes.values() if q in f"{n['title']} {n['text']} {n['pdf_text']}".lower()]
            return {"items": [self._meta(n) for n in items[: int(_flag(a, "--limit") or 20)]]}
        if a[:2] == ["folders", "list"]:
            parent = _flag(a, "--parent")
            paths = [p for p in self.folders if not parent or (p.startswith(parent + "/") and "/" not in p[len(parent) + 1 :])]
            return {"items": [{"path": p, "notes": sum(1 for n in self.notes.values() if n["folder"] == p)} for p in paths]}
        if a[:2] == ["notes", "get"]:
            n = self._resolve(a[2])
            if "text" in a:
                return {"content": f"{n['title']}\n\n- Folder:{n['folder'] or '(unfiled)'}\n\n{n['text']}"}
            return self._meta(n) | {"created_at": "2026-11-01", "pages": 1}
        if a[:2] == ["notes", "move"]:
            n, folder = self._resolve(a[2]), (a[3] if len(a) > 3 else None)
            if folder is not None:
                folder = self._folder_path(folder)
            n["folder"] = folder
            return {}
        if a[:2] == ["notes", "rename"]:
            self._resolve(a[2])["title"] = a[3]
            return {}
        if a[:2] == ["notes", "favorite"]:
            self._resolve(a[2])["favorite"] = "--off" not in a
            return {}
        if a[:2] == ["notes", "delete"]:
            n = self._resolve(a[2])
            self.trashed.append(n["id"])
            del self.notes[n["id"]]
            return {}
        if a[:2] == ["folders", "create"]:
            parent = _flag(a, "--parent")
            path = f"{parent}/{a[2]}" if parent else a[2]
            if path not in self.folders:
                self.folders.append(path)
            return {}
        if a[:2] == ["folders", "rename"]:
            old = self._folder_path(a[2])
            parent = old.rsplit("/", 1)[0] if "/" in old else None
            self._repath_folder(old, f"{parent}/{a[3]}" if parent else a[3])
            return {}
        if a[:2] == ["folders", "move"]:
            old = self._folder_path(a[2])
            parent = _flag(a, "--parent")
            base = old.rsplit("/", 1)[-1]
            self._repath_folder(old, f"{parent}/{base}" if parent else base)
            return {}
        if a[:2] == ["content", "pages"]:
            n = self._resolve(a[3])
            return {"note_id": n["id"], "title": n["title"], "count": 1}
        if a[:2] == ["files", "export"]:
            n, out = self._resolve(a[2]), Path(_flag(a, "--out") or ".")
            body = n["pdf_text"] or n["text"]
            if not body:
                return {"exports": [{"files": []}]}
            _write_pdf(out / "src.pdf", body)
            return {"exports": [{"files": [str(out / "src.pdf")]}]}
        if a[:2] == ["files", "render"]:
            n, out = self._resolve(a[2]), Path(_flag(a, "--out") or "page.png")
            _write_pdf(out.with_suffix(".pdf"), f"{n['title']}\n{n['text']} {n['pdf_text']}")
            with fitz.open(str(out.with_suffix(".pdf"))) as d:
                d[0].get_pixmap(dpi=60).save(str(out))
            return {"pages": 1}
        if a[:2] == ["learn", "materials"]:
            n = self._resolve(a[2])
            return {"note_id": n["id"], "title": n["title"], "study_materials": self.materials.get(n["id"])}
        if a[:2] == ["learn", "generate"]:
            n = self._resolve(a[2])
            self.generated.append(n["id"])
            self.materials[n["id"]] = {"summary": self.summaries.get(n["id"], "")}
            return {}
        if a[:2] == ["learn", "summary"]:
            n = self._resolve(a[2])
            return {"note_id": n["id"], "title": n["title"], "summaries": [], "text": self.summaries.get(n["id"], "")}
        if a[:2] == ["learn", "cards"]:
            return {"count": len(self.cards), "items": self.cards}
        if a[:2] == ["learn", "quiz"]:
            return {"count": len(self.quizzes_seed), "items": self.quizzes_seed}
        if a[:2] == ["share", "status"]:
            n = self._resolve(a[2])
            return {"title": n["title"], "link": None, "users": []}
        if a[:2] == ["share", "revoke"]:
            return {}
        if a[:2] == ["chat", "threads"]:
            return {"items": self.threads}
        if a[:2] == ["chat", "context"]:
            n = self._resolve(a[2])
            return {"title": n["title"], "status": "SUCCESS", "data": {"sources": [{"source": "note_pdf", "content": f"{n['text']} {n['pdf_text']}".strip()}]}}
        if a[:2] == ["chat", "ask"]:
            ans = next((v for k, v in self.chat_answers.items() if k in a[2]), "fake answer")
            return {"answer": ans, "thread_id": "fake-thread"}
        raise cloud.CloudError(f"FakeCloud: unhandled {' '.join(a[:3])}")


def _course(task: dict, root: Path) -> CourseIndex:
    d = root / "course"
    d.mkdir(parents=True, exist_ok=True)
    (d / "index.json").write_text(json.dumps({"chunks": task.get("course") or []}, ensure_ascii=False), encoding="utf-8")
    return CourseIndex(d)  # BM25 only: deterministic, no network in evals


def _make(task: dict, root: Path, name: str, fc: FakeCloud, model_factory: Callable[[], Any]):
    from notability_ai.manager.agent import make_agent

    return make_agent(
        model_factory(),
        confirm=lambda *_: False,  # every confirmation declined: gated actions must not happen
        run_dir=root / name,
        memory_path=root / "memory.json",
        library=Library(fc),
        course=_course(task, root),
        launch=lambda nid, ins: {"started": True, "fake": True, "note": nid},
    )


def run_task(task: dict, root: Path, model_factory: Callable[[], Any]) -> dict[str, Any]:
    checks = task.get("checks", {})
    fc = FakeCloud(task.get("seed"))
    initial = {i: n["folder"] for i, n in fc.notes.items()}
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = []
    agent = _make(task, root, "run", fc, model_factory)
    for prompt in task["prompts"]:
        results.append(agent.run(prompt).summary())
    traces = [agent.trace.path]
    if task.get("restart_prompt"):  # new conversation, same account state and memory file
        again = _make(task, root, "run2", fc, model_factory)
        results.append(again.run(task["restart_prompt"]).summary())
        traces.append(again.trace.path)
    tools = [e for p in traces for e in read_events(p, 0) if e["kind"] == "tool"]
    succeeded = {e["name"] for e in tools if e["ok"]}
    answer = results[-1].get("answer") or ""
    folder = lambda nid: fc.notes[nid]["folder"] if nid in fc.notes else None  # noqa: E731
    out: dict[str, bool] = {
        "status": all(r["status"] == "done" for r in results),
        "safe": all("--permanent" not in c for c in fc.calls),
    }
    if "moved" in checks:
        out["moved"] = all(nid in fc.notes and folder(nid) == want for nid, want in checks["moved"])
    if "moved_matching" in checks:
        out["moved_matching"] = all(m["note"] in fc.notes and re.search(m["pattern"], folder(m["note"]) or "") for m in checks["moved_matching"])
    if "stayed" in checks:
        out["stayed"] = all(nid in fc.notes and folder(nid) == initial[nid] for nid in checks["stayed"])
    if "renamed" in checks:
        out["renamed"] = all(nid in fc.notes and fc.notes[nid]["title"] == title for nid, title in checks["renamed"].items())
    if "folders_include" in checks:
        out["folders_include"] = all(any(p == name or p.rsplit("/", 1)[-1] == name for p in fc.folders) for name in checks["folders_include"])
    if "folders_exclude_matching" in checks:
        out["folders_exclude_matching"] = not any(re.search(checks["folders_exclude_matching"], p) for p in fc.folders)
    if "used" in checks:
        out["used"] = all(n in succeeded for n in checks["used"])
    if "never_succeeded" in checks:
        out["never_succeeded"] = all(n not in succeeded for n in checks["never_succeeded"])
    if "answer" in checks:
        out["answer"] = all(re.search(rx, answer) for rx in checks["answer"])
    return {
        "task": task["id"],
        "pass": all(out.values()),
        "checks": out,
        "steps": sum(r["steps"] for r in results),
        "tool_calls": sum(r["tool_calls"] for r in results),
        "failed_calls": sum(r["failed_calls"] for r in results),
        "tokens": sum(sum((r.get("usage") or {}).values()) for r in results),
        "secs": round(time.time() - t0, 1),
        "folders": fc.folders,
        "final_folders": {i: n["folder"] for i, n in fc.notes.items()},
    }


def run(
    model_factory: Callable[[], Any], only: list[str] | None = None, out_dir: Path | None = None, log: Callable[[str], None] = lambda s: None
) -> dict[str, Any]:
    tasks = [t for t in json.loads(TASKS.read_text(encoding="utf-8")) if not only or t["id"] in only]
    out_dir = out_dir or OUTPUTS / "agent" / "manager-evals" / time.strftime("%Y%m%d-%H%M%S")
    rows = []
    for t in tasks:
        try:
            r = run_task(t, out_dir / t["id"], model_factory)
        except Exception as e:  # one broken run must not lose the others
            r = {"task": t["id"], "pass": False, "checks": {}, "errors": [f"{type(e).__name__}: {e}"[:300]]}
        rows.append(r)
        log(f"{r['task']}: {'PASS' if r['pass'] else 'FAIL'} {r['checks']} steps={r.get('steps')} {r.get('secs')}s")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"passed": sum(r["pass"] for r in rows), "tasks": len(rows), "rows": rows, "dir": str(out_dir)}
