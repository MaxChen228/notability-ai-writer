"""Edit a note that already lives in the signed-in Notability account: open it as the paper, write on it, and
send only the new handwriting back into the SAME note (nothing is re-imported or replaced).

Reading, pages and erasing go through the `notability` CLI. Writing goes through tools/nb-append, which appends
our strokes in batches as the engine's own cubic Béziers (the CLI's `ink draw` writes one stroke per call, as
straight segments). The background of an opened note is the CLI's local render of it, used for viewing only."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from notability_ai.handwriting.ntb_codec import _stroke_path, encode_notability_path
from notability_ai.paths import ROOT, notability_bin

APPEND_BIN = ROOT / "tools" / "nb-append" / "target" / "release" / "nb-append"


class CloudError(RuntimeError):
    pass


class Cloud:
    """The account. One method per remote action, so tests can stand in for it."""

    def _cli(self, *args: str, timeout: int = 180) -> Any:
        exe = notability_bin()
        if exe is None:
            raise CloudError("notability CLI not found (expected ~/.cargo/bin/notability)")
        r = subprocess.run([exe, *args, "--format", "json"], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise CloudError(f"notability {' '.join(args[:3])} failed: {(r.stderr or r.stdout).strip()[:300]}")
        return json.loads(r.stdout)

    def list_notes(self, query: str | None = None, folder: str | None = None, limit: int = 20) -> list[dict]:
        if query:
            res = self._cli("notes", "search", query, "--limit", str(limit))
        else:
            res = self._cli("notes", "list", "--limit", str(limit), *(["--folder", folder] if folder else []))
        items = res.get("items") or res.get("results") or res.get("notes") or []
        return [{k: n.get(k) for k in ("id", "title", "folder", "updated_at")} for n in items]

    def pages(self, ref: str) -> dict:
        """{"note_id", "title", "count"} for a note given by id or exact title."""
        return self._cli("content", "pages", "list", ref)

    def render(self, note_id: str, out: Path) -> Path:
        res = self._cli("files", "export", note_id, "--to", "pdf", "--no-label", "--out", str(out))
        files = [f for e in res.get("exports", []) for f in e.get("files", [])]
        if not files:
            raise CloudError("the note could not be rendered")
        return Path(files[0]) if Path(files[0]).is_absolute() else Path.cwd() / files[0]

    def add_pages(self, note_id: str, count: int, grid: bool) -> None:
        self._cli("content", "pages", "add", note_id, "--count", str(count), *(["--template", "grid"] if grid else []))

    def ink(self, note_id: str) -> list[dict]:
        return self._cli("content", "ink", "list", note_id).get("items", [])

    def erase(self, note_id: str, ids: list[str]) -> None:
        for i in range(0, len(ids), 100):
            self._cli("content", "ink", "erase", note_id, *ids[i : i + 100])

    def append(self, note_id: str, ops: list[dict]) -> list[str]:
        if not APPEND_BIN.exists():
            raise CloudError("build the writer first: cargo build --release --manifest-path tools/nb-append/Cargo.toml")
        r = subprocess.run([str(APPEND_BIN)], input=json.dumps({"note": note_id, "ops": ops}), capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise CloudError(f"writing to the note failed: {r.stderr.strip()[:300]}")
        out = json.loads(r.stdout)
        if out.get("error"):  # part of it arrived: take that part back out, so a retry cannot double it
            if out["ids"]:
                self.erase(note_id, out["ids"])
            raise CloudError(f"writing to the note failed: {out['error'][:300]}")
        return out["ids"]


def ink_op(stroke: dict, page: int) -> dict | None:
    """One engine stroke as a CreateInk op on 1-based `page`; None for a stroke with no path."""
    path = _stroke_path(stroke, 0.25)
    if path is None:
        return None
    ox, oy, cmds, _, _ = path
    far = max((abs(v) for c in cmds for v in c[1:-1]), default=0.0)
    r, g, b, a = stroke.get("rgba", (0, 0, 0, 255))
    value = {
        "origin": {"x": float(ox), "y": float(oy)},
        "style": 1,
        "color": {"bitsR": r, "bitsG": g, "bitsB": b, "bitsA": a},
        "width": float(stroke.get("width", 0.5977)),
        "encodedCenterPath": list(encode_notability_path([tuple(c) for c in cmds], use_f32=far > 256.0, opacity=a)),
        "styleMap": [{"backingPencilSeed": 0, "backingPencilReferencePoint": {"x": 0.0, "y": 0.0}, "backingDashPhase": 0.0, "backingDashPeriod": 0.0}],
    }
    return {"type": "CreateInk", "page": page, "value": value}


def signature(block: Any) -> str:
    return hashlib.sha1(json.dumps([block.page, block.strokes], sort_keys=True).encode()).hexdigest()[:16]


def open_note(doc: Any, cloud: Cloud, ref: str) -> dict:
    """Make the paper show cloud note `ref`; what was on the paper is gone."""
    info = cloud.pages(ref)
    with tempfile.TemporaryDirectory() as tmp:
        pdf = cloud.render(info["note_id"], Path(tmp)).read_bytes()
    doc.open_cloud(info["note_id"], info["title"], pdf)
    return {"note_id": info["note_id"], "title": info["title"], "pages": len(doc.pages)}


def pending(doc: Any) -> dict:
    """What `save_note` would change: blocks to write, earlier strokes to remove, pages to add."""
    link = doc.cloud
    if not link:
        raise CloudError("no cloud note is open: open one first")
    now = {b.id: signature(b) for b in doc.blocks}
    sent = link["sent"]
    if len(doc.pages) < link["remote_pages"]:
        raise CloudError("pages of the original note cannot be deleted from here")
    base = link["base_pages"]
    if any(p.kind != "blank" for p in doc.pages[base:]) or any(p.source != link["source"] or p.src_page != i for i, p in enumerate(doc.pages[:base])):
        raise CloudError("only blank pages added at the END of a cloud note can be saved")
    write = [b for b in doc.blocks if sent.get(b.id, {}).get("sig") != now[b.id]]
    remove = [i for k, v in sent.items() if now.get(k) != v["sig"] for i in v["ids"]]
    return {"write": write, "remove": remove, "new_pages": len(doc.pages) - link["remote_pages"]}


def save_note(doc: Any, cloud: Cloud) -> dict:
    """Bring the note up to date with the paper. Safe to call again: unchanged blocks are not rewritten."""
    with doc.lock:
        todo = pending(doc)
        link = doc.cloud
        note = link["note_id"]
        if todo["new_pages"]:
            added = doc.pages[link["remote_pages"] :]
            cloud.add_pages(note, len(added), all(p.grid for p in added))
            link["remote_pages"] = len(doc.pages)
            doc.save()
        ops, owner = [], []
        for b in todo["write"]:
            for st in b.strokes:
                op = ink_op(st, b.page + 1)
                if op:
                    ops.append(op)
                    owner.append(b.id)
        ids = cloud.append(note, ops) if ops else []
        # new ink first, old ink second: an interruption can leave an extra copy, never a hole
        if todo["remove"]:
            cloud.erase(note, todo["remove"])
        keep = {b.id for b in doc.blocks}
        link["sent"] = {k: v for k, v in link["sent"].items() if k in keep}
        for b in todo["write"]:
            link["sent"][b.id] = {"sig": signature(b), "ids": [i for i, o in zip(ids, owner) if o == b.id]}
        doc.save()
        return {"note_id": note, "title": link["title"], "strokes_written": len(ids), "strokes_removed": len(todo["remove"]), "pages_added": todo["new_pages"]}
