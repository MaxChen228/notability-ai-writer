"""The live paper: pages (blank, or from an uploaded PDF / image), handwriting blocks on them, persistence, export.

A block is one `write` by the agent: LaTeX lines laid out top-down in a region of one page by the same engine as
`nbw build` (flow.Builder), with the rendered strokes stored, so reloading never re-randomises the handwriting.
Coordinates are PDF points, page 612x792, y down. Everything lives in one session folder:

  <dir>/doc.json            pages, blocks (with strokes), uploads
  <dir>/uploads/<file>      what the user dropped in
  <dir>/bg/<page>.png       rendered page backgrounds (cache)
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import fitz

from notability_ai.handwriting.flow import Builder, draw_grid
from notability_ai.handwriting.ntb_codec import write_ntb
from notability_ai.handwriting.pdf_layout import detect_pdf_writable_regions
from notability_ai.handwriting.strokes import ink_bbox, shift_stroke_xy
from notability_ai.studio import circuit_sim, diagram_engine

W, H = 612.0, 792.0
MARGIN = (62.0, 58.0, W - 50.0, H - 48.0)  # writable area of a blank page
GAP = 14.0  # vertical gap between blocks


@dataclass
class Page:
    kind: str  # blank | pdf | image
    source: str | None = None  # upload file name
    src_page: int = 0
    grid: bool = False
    w: float = W
    h: float = H


@dataclass
class Block:
    id: str
    page: int
    region: list[float]
    lines: list[Any]
    bbox: list[float]
    strokes: list[dict] = field(default_factory=list)
    comp: str | None = None  # diagram component id when this block IS a component (pin registry follows moves)
    net: dict | None = None  # {"gate": kind} or {"wire": [[x, y], ...]}: what the drawn item means electrically


def stroke_path(st: dict) -> str:
    """Engine stroke -> SVG path data in page points (cubic Béziers kept exact)."""
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        out = []
        for c in cmds:
            if c[0] == "M":
                out.append(f"M{ox + c[1]:.2f} {oy + c[2]:.2f}")
            else:
                out.append(f"C{ox + c[1]:.2f} {oy + c[2]:.2f} {ox + c[3]:.2f} {oy + c[4]:.2f} {ox + c[5]:.2f} {oy + c[6]:.2f}")
        return "".join(out)
    pts = st["pts"]
    return "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y, _ in pts) if pts else ""


_BOXED = re.compile(r"^\s*\\boxed\{(.*)\}\s*$", re.S)


def normalize_line(ln: Any) -> Any:
    """A whole-line \\boxed{X} (models write it out of habit) -> the engine's {"t": X, "box": true}."""
    t = ln if isinstance(ln, str) else ln.get("t", "") if isinstance(ln, dict) else ""
    m = _BOXED.match(t)
    if not m:
        return ln
    return {**(ln if isinstance(ln, dict) else {}), "t": m.group(1), "box": True}


def _jsonable(st: dict) -> dict:
    return json.loads(json.dumps(st))  # tuples -> lists, consistent on reload


class Document:
    def __init__(self, root: Path, layout: bool = True, fontsize: float = 13.0, seed: int = 1):
        self.root = Path(root)
        (self.root / "uploads").mkdir(parents=True, exist_ok=True)
        (self.root / "bg").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.pages: list[Page] = [Page("blank")]
        self.blocks: list[Block] = []
        self.uploads: list[str] = []
        self.cloud: dict | None = None  # the Notability note this paper is editing (see notability_ai.cloud)
        self.title = "Untitled"
        self._cfg = {"layout": layout, "fontsize": fontsize, "seed": seed}
        self._builder = None
        self._draw_seq = 0
        # Component pins by id, remembered across draw calls (and reloads) so a later one-wire repair
        # can reference pins without recomputing coordinates. Coordinates are page points.
        self.pin_registry: dict[str, dict[str, list[float]]] = {}
        self._undo: list[tuple[list[Page], list[Block], str, dict[str, dict[str, list[float]]]]] = []
        if (self.root / "doc.json").exists():
            self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        d = json.loads((self.root / "doc.json").read_text(encoding="utf-8"))
        self.title = d.get("title", self.title)
        self.pages = [Page(**p) for p in d["pages"]]
        self.blocks = [Block(**b) for b in d["blocks"]]  # old files lack `comp`: dataclass default covers it
        self.pin_registry = d.get("pins", {}) or {}
        self.uploads = d.get("uploads", [])
        self.cloud = d.get("cloud")

    def save(self) -> None:
        with self.lock:
            d = {
                "title": self.title,
                "pages": [asdict(p) for p in self.pages],
                "blocks": [asdict(b) for b in self.blocks],
                "uploads": self.uploads,
                "pins": self.pin_registry,
                "cloud": self.cloud,
            }
            tmp = self.root / "doc.json.tmp"
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.root / "doc.json")

    # ------------------------------------------------------------------ undo
    # Every change goes through _checkpoint() first. Snapshots are shallow (list copies): Page and Block objects
    # are never modified in place after creation - a change replaces the object - so old snapshots stay valid.
    UNDO_DEPTH = 50

    def _checkpoint(self) -> None:
        pins_copy = {cid: {p: list(v) for p, v in pp.items()} for cid, pp in self.pin_registry.items()}
        self._undo.append((list(self.pages), list(self.blocks), self.title, pins_copy))
        del self._undo[: -self.UNDO_DEPTH]

    def undo(self) -> bool:
        """Revert the last change (by the user or the agent). False if there is nothing to undo."""
        with self.lock:
            if not self._undo:
                return False
            self.pages, self.blocks, self.title, self.pin_registry = self._undo.pop()
            self.save()
            return True

    def set_title(self, title: str) -> str:
        with self.lock:
            title = title.strip()
            if title and title != self.title:
                self._checkpoint()
                self.title = title
                self.save()
            return self.title

    # ------------------------------------------------------------------ pages & uploads
    def apply_prefs(self, fontsize: float | None = None, grid: bool = False) -> None:
        """Remembered preferences, enforced here rather than left to the model: handwriting size, and a grid on a
        still-untouched blank note."""
        with self.lock:
            if fontsize and fontsize != self._cfg["fontsize"]:
                self._cfg["fontsize"], self._builder = fontsize, None
            if grid and not self.blocks and len(self.pages) == 1 and self.pages[0].kind == "blank" and not self.pages[0].grid:
                self.pages = [replace(self.pages[0], grid=True)]
                self.save()

    def add_page(self, after: int | None = None, grid: bool = False) -> int:
        with self.lock:
            self._checkpoint()
            i = len(self.pages) if after is None else after + 1
            self.pages.insert(i, Page("blank", grid=grid))
            self.blocks = [replace(b, page=b.page + 1) if b.page >= i else b for b in self.blocks]
            self.save()
            return i

    def delete_page(self, i: int) -> int:
        """Remove page i and the writing on it. The paper always keeps at least one page."""
        with self.lock:
            if not 0 <= i < len(self.pages):
                raise ValueError(f"page {i} out of range (0..{len(self.pages) - 1})")
            self._checkpoint()
            self.pages.pop(i)
            self.blocks = [replace(b, page=b.page - 1) if b.page > i else b for b in self.blocks if b.page != i]
            if not self.pages:
                self.pages = [Page("blank")]
            self.save()
            return len(self.pages)

    def open_cloud(self, note_id: str, title: str, pdf: bytes) -> None:
        """Replace the paper with a render of a cloud note. Not undoable: undo must not detach ink already saved."""
        with self.lock:
            name = f"cloud-{uuid.uuid4().hex[:8]}.pdf"
            (self.root / "uploads" / name).write_bytes(pdf)
            self.pages = [Page("pdf", name, i, w=pg.rect.width, h=pg.rect.height) for i, pg in enumerate(fitz.open(stream=pdf, filetype="pdf"))]
            self.blocks, self.pin_registry, self._undo, self.title = [], {}, [], title
            self.uploads.append(name)
            self.cloud = {"note_id": note_id, "title": title, "source": name, "base_pages": len(self.pages), "remote_pages": len(self.pages), "sent": {}}
            self.save()

    def add_upload(self, name: str, data: bytes) -> dict[str, Any]:
        """Store a file; PDFs and images become pages (replacing a still-empty first blank page)."""

        safe = "".join(c if c.isalnum() or c in "._- " else "_" for c in Path(name).name).strip() or "upload"
        stem, suf = Path(safe).stem, Path(safe).suffix.lower()
        k = 1
        while (self.root / "uploads" / safe).exists():
            safe = f"{stem}-{k}{suf}"
            k += 1
        path = self.root / "uploads" / safe
        path.write_bytes(data)
        with self.lock:
            self._checkpoint()
            self.uploads.append(safe)
            new: list[Page] = []
            if suf == ".pdf":
                new = [Page("pdf", safe, i, w=pg.rect.width, h=pg.rect.height) for i, pg in enumerate(fitz.open(str(path)))]
            elif suf in (".png", ".jpg", ".jpeg", ".heic", ".webp"):
                new = [Page("image", safe)]
            if new:
                untouched = len(self.pages) == 1 and self.pages[0].kind == "blank" and not self.blocks
                if untouched:
                    self.pages = new
                else:
                    self.pages.extend(new)
            self.save()
            first = self.pages.index(new[0]) if new else None
        return {"file": safe, "pages_added": len(new), "first_page": first}

    def background_png(self, i: int) -> Path | None:
        """Rendered background of page i (None for blank pages)."""

        p = self.pages[i]
        if p.kind == "blank":
            return None
        out = self.root / "bg" / f"{p.source}.{p.src_page}.png"
        if not out.exists():
            doc = fitz.open()
            self._place(doc, p)
            doc[0].get_pixmap(dpi=144).save(str(out))
        return out

    def _place(self, doc, p: Page) -> None:
        """Append page p's background to a PDF: uploaded PDF page as is, image placed at the top, blank empty."""

        if p.kind == "pdf":
            doc.insert_pdf(fitz.open(str(self.root / "uploads" / p.source)), from_page=p.src_page, to_page=p.src_page)
            return
        pg = doc.new_page(width=p.w, height=p.h)
        if p.kind == "image":
            path = str(self.root / "uploads" / p.source)
            pix = fitz.Pixmap(path)
            w = min(p.w - 80, pix.width * 0.75)
            h = min(w * pix.height / pix.width, p.h - 80)
            w = h * pix.width / pix.height
            pg.insert_image(fitz.Rect(40, 40, 40 + w, 40 + h), filename=path)

    def page_pdf_doc(self):
        """All pages as one PDF (backgrounds for export): blank pages blank, images placed at the top."""

        doc = fitz.open()
        for p in self.pages:
            self._place(doc, p)
            if p.kind == "blank" and p.grid:
                draw_grid(doc[-1])
        return doc

    # ------------------------------------------------------------------ reading
    def describe(self) -> dict[str, Any]:
        """What the agent sees: pages (text excerpt + writable zones for PDF pages), blocks, uploads."""

        pages = []
        zones_cache: dict[str, list] = {}
        for i, p in enumerate(self.pages):
            d: dict[str, Any] = {"page": i, "kind": p.kind, "size": [round(p.w), round(p.h)]}
            if p.kind == "pdf":
                path = str(self.root / "uploads" / p.source)
                d["source"] = f"{p.source} p{p.src_page + 1}"
                txt = fitz.open(path)[p.src_page].get_text().strip()
                d["text"] = txt[:1500] + ("..." if len(txt) > 1500 else "") if txt else "(no text layer: scanned or handwritten)"
                if path not in zones_cache:
                    zones_cache[path] = detect_pdf_writable_regions(path)
                pg = next((z for z in zones_cache[path] if z.get("page") == p.src_page), None)
                d["zones"] = [
                    {"region": [round(z["x0"]), round(z["y0"]), round(z["x1"]), round(z["y1"])], "below": z["after_text"]} for z in (pg or {}).get("zones", [])
                ]
            elif p.kind == "image":
                d["source"] = p.source
                d["text"] = "(image page: no text extracted)"
            d["free_from_y"] = round(self.cursor(i))
            pages.append(d)
        blocks = [
            {"id": b.id, "page": b.page, "bbox": [round(v) for v in b.bbox], "lines": [ln if isinstance(ln, str) else ln.get("t", "") for ln in b.lines]}
            for b in self.blocks
        ]
        return {"title": self.title, "pages": pages, "blocks": blocks, "uploads": self.uploads, "units": "pt, origin top-left, y down"}

    def cursor(self, page: int) -> float:
        """Top of the free space below the last block on a page."""
        ys = [b.bbox[3] for b in self.blocks if b.page == page]
        if ys:
            return max(ys) + GAP
        p = self.pages[page]
        return MARGIN[1] if p.kind == "blank" else 40.0

    # ------------------------------------------------------------------ writing
    def _get_builder(self):
        if self._builder is None:
            self._builder = Builder({"fontsize": self._cfg["fontsize"], "seed": self._cfg["seed"], "layout": self._cfg["layout"]})
        return self._builder

    def write(self, lines: list[Any], page: int | None = None, region: list[float] | None = None) -> tuple[Block, dict[str, Any]]:
        """Lay `lines` into `region` (default: the free space below the last block of `page`, default last page).
        Lines that do not fit are NOT written; they are returned so the caller can add a page and continue."""
        with self.lock:
            page = len(self.pages) - 1 if page is None else page
            if not 0 <= page < len(self.pages):
                raise ValueError(f"page {page} out of range (0..{len(self.pages) - 1})")
            if region is None:
                p = self.pages[page]
                region = [MARGIN[0], self.cursor(page) - 10.0, p.w - (W - MARGIN[2]), p.h - (H - MARGIN[3])]
            if len(region) != 4 or region[2] - region[0] < 40 or region[3] - region[1] < 12:
                raise ValueError("region must be [x0, y0, x1, y1] in points, at least 40 x 12")
            lines = [normalize_line(ln) for ln in lines]
            b = self._get_builder()
            b.warn = {"missing": {}, "shrunk": [], "stripped": [], "overflow": []}
            before = dict(b.bank.missing)
            strokes: list[dict] = []
            items = [("w", i, s) for i, s in enumerate(lines)]
            rem = b.fill(items, region, page, strokes)
            written = len(lines) - len(rem)
            if not strokes:
                raise ValueError("nothing fits in that region: use a lower region, another page, or add_page")
            missing = {k: v - before.get(k, 0) for k, v in b.bank.missing.items() if v > before.get(k, 0)}
            if missing:  # fail fast: a placeholder dash on paper is worse than a rejected call the model can fix
                raise ValueError(
                    f"missing glyphs for {sorted(missing)}: nothing was written. "
                    "Rewrite those lines without them (English/LaTeX spelling, ASCII only) and retry."
                )

            for s in strokes:
                s["page"] = page
            bb = list(ink_bbox(strokes))
            self._checkpoint()
            blk = Block(uuid.uuid4().hex[:6], page, [float(v) for v in region], list(lines[:written]), bb, [_jsonable(s) for s in strokes])
            self.blocks.append(blk)
            self.save()
            report = {
                "block": blk.id,
                "page": page,
                "bbox": [round(v) for v in bb],
                "lines_written": written,
                "not_written": [ln for _, _, ln in rem],
                "warn": {k: v for k, v in {"missing": missing, "shrunk": b.warn["shrunk"], "stripped": b.warn["stripped"]}.items() if v},
            }
            return blk, report

    def draw(self, items: list[Any], page: int | None = None, default_size: float = 1.0) -> tuple[list[Block], dict[str, Any]]:
        """Draw a circuit/diagram: components + pin wires + freehand paths, labels in the user's glyphs.
        Returns ONE BLOCK PER ITEM (gate/wire/path) plus one per label, so the agent can move/erase/repair
        a single part instead of redrawing the whole diagram.
        Geometry (pins, rotations, elbows) is computed by diagram_engine; invalid items raise ValueError
        with a model-readable message. Like write(), the strokes are stored once — never re-randomised."""
        with self.lock:
            page = len(self.pages) - 1 if page is None else page
            if not 0 <= page < len(self.pages):
                raise ValueError(f"page {page} out of range (0..{len(self.pages) - 1})")
            rng = random.Random(self._cfg["seed"] * 7919 + self._draw_seq)
            self._draw_seq += 1
            built = diagram_engine.build(items, rng, default_size, known_pins=self.known_pins())
            strokes: list[dict] = list(built["strokes"])
            b = self._get_builder()
            b.warn = {"missing": {}, "shrunk": [], "stripped": [], "overflow": []}
            before = dict(b.bank.missing)
            label_errors: list[str] = []
            label_strokes: list[tuple[str, list[dict]]] = []  # each label is its OWN block (move/erase it alone)
            # Page-level clearance: within-call avoidance already ran in the engine; here a label must also
            # dodge ink from EARLIER draw calls (wires drawn after this label's gate was placed, etc.).
            # Rects are per-stroke bboxes of existing blocks on this page (stroke-level, not block-level).
            _page_boxes: list[tuple[float, float, float, float]] = []
            for _b in self.blocks:
                if _b.page != page:
                    continue
                for _s in _b.strokes:
                    if "raw_bezier" in _s:
                        _ox, _oy, _cmds = _s["raw_bezier"]
                        _xs = [_ox] + [_ox + c[k] for c in _cmds for k in (1, 3, 5) if c[0] == "C"] + [_ox + c[1] for c in _cmds if c[0] == "M"]
                        _ys = [_oy] + [_oy + c[k] for c in _cmds for k in (2, 4, 6) if c[0] == "C"] + [_oy + c[2] for c in _cmds if c[0] == "M"]
                        if _xs and _ys:
                            _page_boxes.append((min(_xs), min(_ys), max(_xs), max(_ys)))

            def _page_hits(x: float, y: float, text: str) -> bool:
                box = (x - 2, y - 12, x + 2 + 7.5 * len(text), y + 2)
                return any(box[0] < r[2] + 2 and box[2] > r[0] - 2 and box[1] < r[3] + 2 and box[3] > r[1] - 2 for r in _page_boxes)

            for i, lab in enumerate(built["labels"]):
                before_lab = dict(b.bank.missing)
                for _dx, _dy in ((0, 0), (0, -16), (0, 16), (-16, 0), (16, 0), (0, -30), (0, 30)):
                    if not _page_hits(lab["x"] + _dx, lab["y"] + _dy, lab["text"]):
                        lab["x"] += _dx
                        lab["y"] += _dy
                        break
                try:
                    sts, _, _ = b.line({"t": lab["text"], "fs": 17}, "draw", i, lab["x"] - 6.0, lab["x"] + 280.0, lab["y"], page)
                    lab_missing = sorted(k for k, v in b.bank.missing.items() if v > before_lab.get(k, 0))
                    if lab_missing:  # skip just this label (a placeholder dash would read as dirt); report it
                        label_errors.append(f"label {lab['text']!r}: missing glyphs {lab_missing} — redraw this label without them (ASCII)")
                    elif sts:
                        label_strokes.append((lab["text"], list(sts)))
                except Exception as e:  # one bad label must not sink the whole diagram
                    label_errors.append(f"label {lab['text']!r}: {str(e)[:120]}")
            if not strokes and not label_strokes:
                raise ValueError("nothing was drawn (empty items or all labels failed)")
            for s in strokes:
                s["page"] = page
            for _, sts in label_strokes:
                for s in sts:
                    s["page"] = page
            # One block per item (gate / wire / path) and one per label: repair granularity matches error
            # granularity, so fixing one label or wire never forces redrawing the whole circuit.
            blocks: list[Block] = []
            for g in built.get("groups", []):
                a, z = g["range"]
                sts = strokes[a:z]
                if not sts:
                    continue
                bb = list(ink_bbox(sts))
                blocks.append(
                    Block(
                        uuid.uuid4().hex[:6],
                        page,
                        [bb[0] - 4.0, bb[1] - 4.0, bb[2] + 4.0, bb[3] + 4.0],
                        [g["what"]],
                        bb,
                        [_jsonable(s) for s in sts],
                        comp=g.get("cid"),
                        net=g.get("net"),
                    )
                )
            for text, sts in label_strokes:
                bb = list(ink_bbox(sts))
                blocks.append(
                    Block(
                        uuid.uuid4().hex[:6], page, [bb[0] - 4.0, bb[1] - 4.0, bb[2] + 4.0, bb[3] + 4.0], [f"label {text!r}"], bb, [_jsonable(s) for s in sts]
                    )
                )
            if not blocks:
                raise ValueError("nothing was drawn (empty items or all labels failed)")
            all_strokes = strokes + [s for _, sts in label_strokes for s in sts]
            bb_all = list(ink_bbox(all_strokes))
            self._checkpoint()
            for cid, pp in built["pins"].items():  # remember pins so later repairs can use pin refs
                self.pin_registry[cid] = {p: list(v) for p, v in pp.items()}
            self.blocks.extend(blocks)
            self.save()
            missing = {k: v - before.get(k, 0) for k, v in b.bank.missing.items() if v > before.get(k, 0)}
            # Cross-call defect: a NEW wire drawn over an EXISTING label block (engine defects only see
            # this call's own wires/labels). Stroke polylines vs the label's shrunk bbox.
            _cross_defects: list[dict[str, Any]] = []
            _pre_labels = [x for x in self.blocks[: -len(blocks)] if x.page == page and x.lines and str(x.lines[0]).startswith("label")]
            if _pre_labels:
                for _nb in blocks:
                    if _nb.comp is not None or not (_nb.lines and str(_nb.lines[0]).startswith("wire")):
                        continue
                    _segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
                    for _s in _nb.strokes:
                        if "raw_bezier" not in _s:
                            continue
                        _ox, _oy, _cmds = _s["raw_bezier"]
                        _poly = [(_ox, _oy)]
                        for _c in _cmds:
                            if _c[0] == "M":
                                _poly.append((_ox + _c[1], _oy + _c[2]))
                            elif _c[0] == "C":
                                _poly.append((_ox + _c[5], _oy + _c[6]))
                        _segs.extend(zip(_poly, _poly[1:]))
                    for _lb in _pre_labels:
                        _rect = tuple(_lb.bbox)  # ink-tight already; _seg_hits_rect shrinks its own 1pt interior
                        if any(diagram_engine._seg_hits_rect(p, q, _rect) for p, q in _segs):
                            _cross_defects.append({"kind": "wire_crosses_label", "wire": _nb.lines[0], "label_block": _lb.id})
            _pg = self.pages[page]
            report = {
                "block": blocks[0].id,
                "blocks": [
                    {"block": blk.id, "what": blk.lines[0] if blk.lines else "", "bbox": [round(v) for v in blk.bbox]}
                    | ({"id": blk.comp, "pins": sorted(built["pins"][blk.comp])} if blk.comp else {})
                    for blk in blocks
                ],
                "page": page,
                "bbox": [round(v) for v in bb_all],
                "view_region": [
                    round(max(0.0, bb_all[0] - 30)),
                    round(max(0.0, bb_all[1] - 30)),
                    round(min(_pg.w, bb_all[2] + 30)),
                    round(min(_pg.h, bb_all[3] + 30)),
                ],
                "items": len(items),
                "components": built["pins"],
                "wires": len(built["wires"]),
                "warn": {
                    k: v for k, v in {"missing": missing, "label_errors": label_errors, "defects": (built.get("defects") or []) + _cross_defects}.items() if v
                },
            }
            return blocks, report

    def check_circuit(self, page: int, inputs: dict, outputs: dict, steps: list | None = None) -> dict[str, Any]:
        """Simulate the logic circuit drawn on `page` (only what is still on the paper counts)."""
        with self.lock:
            here = [b for b in self.blocks if b.page == page and b.net]
            components = {b.comp: (b.net["gate"], self.pin_registry[b.comp]) for b in here if "gate" in b.net}
            wires = [b.net["wire"] for b in here if "wire" in b.net]
        return circuit_sim.simulate(components, wires, inputs, outputs, steps)

    def known_pins(self) -> dict[str, dict[str, list[float]]]:
        """Pins by component id, and by the block id of the component too (models refer to either)."""
        by_block = {b.id: self.pin_registry[b.comp] for b in self.blocks if b.comp in self.pin_registry}
        return {**by_block, **self.pin_registry}

    def erase(self, block_id: str) -> Block:
        with self.lock:
            blk = next((b for b in self.blocks if b.id == block_id), None)
            if blk is None:
                raise KeyError(f"no block {block_id!r}")
            self._checkpoint()
            self.blocks = [b for b in self.blocks if b is not blk]
            self.save()
            return blk

    def erase_many(self, block_ids: list[str]) -> list[Block]:
        """Erase several blocks at once (one undo step). All ids must exist; nothing is erased otherwise."""
        with self.lock:
            by_id = {b.id: b for b in self.blocks}
            missing = [i for i in block_ids if i not in by_id]
            if missing:
                raise KeyError(f"no blocks {missing}; nothing erased. Known ids: {sorted(by_id)}")
            gone = [by_id[i] for i in dict.fromkeys(block_ids)]  # dedupe, keep caller order
            self._checkpoint()
            drop = {b.id for b in gone}
            self.blocks = [b for b in self.blocks if b.id not in drop]
            self.save()
            return gone

    def _shifted(self, b: Block, dx: float, dy: float, page: int | None) -> Block:
        """The shifted replacement for b (also shifts its remembered pins). Caller checkpoints first."""
        page = b.page if page is None else page
        if not 0 <= page < len(self.pages):
            raise ValueError(f"page {page} out of range")
        strokes = [_jsonable(shift_stroke_xy(s, dx, dy)) for s in b.strokes]
        nb = replace(
            b,
            page=page,
            strokes=strokes,
            bbox=[b.bbox[0] + dx, b.bbox[1] + dy, b.bbox[2] + dx, b.bbox[3] + dy],
            region=[b.region[0] + dx, b.region[1] + dy, b.region[2] + dx, b.region[3] + dy],
            net={"wire": [[x + dx, y + dy] for x, y in b.net["wire"]]} if b.net and "wire" in b.net else b.net,
        )
        if b.comp and b.comp in self.pin_registry:  # the component moved: its remembered pins move with it
            self.pin_registry[b.comp] = {p: [v[0] + dx, v[1] + dy] for p, v in self.pin_registry[b.comp].items()}
        return nb

    def move_many(self, items: list[dict[str, Any]]) -> list[Block]:
        """Shift several blocks at once (one undo step). Items: {"block", "dx", "dy", "page"?}.
        All ids must exist and be unique; nothing is moved otherwise."""
        with self.lock:
            by_id = {b.id: b for b in self.blocks}
            plan: list[tuple[Block, float, float, int | None]] = []
            seen: set[str] = set()
            for it in items:
                if not isinstance(it, dict) or "block" not in it or "dx" not in it or "dy" not in it:
                    raise ValueError(f"move items need {{'block', 'dx', 'dy'}}, got {it!r}")
                bid = str(it["block"])
                if bid in seen:
                    raise ValueError(f"block {bid!r} listed twice in one move; combine its shifts into one dx/dy")
                seen.add(bid)
                if bid not in by_id:
                    raise KeyError(f"no block {bid!r}; nothing moved. Known ids: {sorted(by_id)}")
                pg = it.get("page")
                if pg is not None and not (isinstance(pg, int) and 0 <= pg < len(self.pages)):
                    raise ValueError(f"page {pg} out of range (0..{len(self.pages) - 1}); nothing moved")
                plan.append((by_id[bid], float(it["dx"]), float(it["dy"]), pg))
            self._checkpoint()
            moved: list[Block] = []
            for b, dx, dy, pg in plan:
                nb = self._shifted(b, dx, dy, pg)
                self.blocks = [nb if x.id == b.id else x for x in self.blocks]
                moved.append(nb)
            self.save()
            return moved

    def move(self, block_id: str, dx: float, dy: float, page: int | None = None) -> Block:
        """Shift a block by (dx, dy) pt, optionally onto another page (same coordinates there)."""

        with self.lock:
            i = next((k for k, b in enumerate(self.blocks) if b.id == block_id), None)
            if i is None:
                raise KeyError(f"no block {block_id!r}")
            b = self.blocks[i]
            page = b.page if page is None else page
            if not 0 <= page < len(self.pages):
                raise ValueError(f"page {page} out of range")
            self._checkpoint()
            nb = self._shifted(b, dx, dy, page)
            self.blocks = self.blocks[:i] + [nb] + self.blocks[i + 1 :]
            self.save()
            return nb

    def ui_block(self, b: Block) -> dict[str, Any]:
        return {
            "id": b.id,
            "page": b.page,
            "bbox": [round(v, 1) for v in b.bbox],
            "paths": [[stroke_path(s), round(s.get("width", 0.6), 3), s.get("dur_ms", 150)] for s in b.strokes],
        }

    def ui_state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "title": self.title,
                "pages": [{"kind": p.kind, "w": p.w, "h": p.h, "grid": p.grid, "label": p.source or ""} for p in self.pages],
                "blocks": [self.ui_block(b) for b in self.blocks],
            }

    def render_png(self, i: int, region: list[float] | None = None, labels: bool = True, max_px: int = 1500) -> bytes:
        """Page i as the user sees it (background + ink), optionally cropped to region (pt). labels: each block's
        id in small gray at its top-right corner, so a viewer can refer to blocks."""

        with self.lock:
            p = self.pages[i]
            doc = fitz.open()
            self._place(doc, p)
            pg = doc[0]
            if p.kind == "blank" and p.grid:
                draw_grid(pg)
            sh = pg.new_shape()
            for b in (b for b in self.blocks if b.page == i):
                for st in b.strokes:
                    if "raw_bezier" in st:
                        ox, oy, cmds = st["raw_bezier"]
                        cur = None
                        for c in cmds:
                            if c[0] == "M":
                                cur = fitz.Point(ox + c[1], oy + c[2])
                            else:
                                q = [fitz.Point(ox + c[k], oy + c[k + 1]) for k in (1, 3, 5)]
                                sh.draw_bezier(cur, q[0], q[1], q[2])
                                cur = q[2]
                    elif len(st.get("pts") or []) > 1:
                        sh.draw_polyline([fitz.Point(x, y) for x, y, _ in st["pts"]])
                    sh.finish(color=(0.07, 0.07, 0.07), width=max(0.55, st.get("width", 0.6) * 1.5), lineCap=1, lineJoin=1, closePath=False)
                if labels:
                    sh.insert_text(fitz.Point(b.bbox[2] + 2, b.bbox[1] + 5), b.id, fontsize=5, color=(0.55, 0.55, 0.55))
            sh.commit()
            clip = fitz.Rect(*region) & pg.rect if region else pg.rect
            zoom = min(4.0, max_px / max(clip.width, clip.height))
            return pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip).tobytes("png")

    # ------------------------------------------------------------------ export
    def export_ntb(self, out: Path, title: str | None = None) -> dict[str, Any]:

        with self.lock:
            out.parent.mkdir(parents=True, exist_ok=True)
            bg = out.with_suffix(".bg.pdf")
            self.page_pdf_doc().save(str(bg), garbage=4, deflate=True)
            strokes = [{**s, "page": b.page} for b in self.blocks for s in b.strokes]
            for s in strokes:
                if "raw_bezier" in s:
                    s["raw_bezier"] = (s["raw_bezier"][0], s["raw_bezier"][1], [tuple(c) for c in s["raw_bezier"][2]])
                elif "pts" in s:
                    s["pts"] = [tuple(p) for p in s["pts"]]
            info = write_ntb(str(out), str(bg), title or self.title, strokes)
            return {"ntb": str(out), "pages": len(self.pages), "strokes": info["num_strokes"]}
