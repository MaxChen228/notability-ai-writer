"""The live paper: pages (blank, or from an uploaded PDF / image), handwriting blocks on them, persistence, export.

A block is one `write` by the agent: LaTeX lines laid out top-down in a region of one page by the same engine as
`nbw build` (flow._Builder), with the rendered strokes stored, so reloading never re-randomises the handwriting.
Coordinates are PDF points, page 612x792, y down. Everything lives in one session folder:

  <dir>/doc.json            pages, blocks (with strokes), uploads
  <dir>/uploads/<file>      what the user dropped in
  <dir>/bg/<page>.png       rendered page backgrounds (cache)
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

W, H = 612.0, 792.0
MARGIN = (62.0, 58.0, W - 50.0, H - 48.0)  # writable area of a blank page
GAP = 14.0  # vertical gap between blocks


@dataclass
class Page:
    kind: str  # blank | pdf | image
    source: Optional[str] = None  # upload file name
    src_page: int = 0
    grid: bool = False
    w: float = W
    h: float = H


@dataclass
class Block:
    id: str
    page: int
    region: List[float]
    lines: List[Any]
    bbox: List[float]
    strokes: List[dict] = field(default_factory=list)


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
        self.pages: List[Page] = [Page("blank")]
        self.blocks: List[Block] = []
        self.uploads: List[str] = []
        self.title = "Untitled"
        self._cfg = {"layout": layout, "fontsize": fontsize, "seed": seed}
        self._builder = None
        self._undo: List[Tuple[List[Page], List[Block], str]] = []
        if (self.root / "doc.json").exists():
            self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        d = json.loads((self.root / "doc.json").read_text(encoding="utf-8"))
        self.title = d.get("title", self.title)
        self.pages = [Page(**p) for p in d["pages"]]
        self.blocks = [Block(**b) for b in d["blocks"]]
        self.uploads = d.get("uploads", [])

    def save(self) -> None:
        with self.lock:
            d = {"title": self.title, "pages": [asdict(p) for p in self.pages],
                 "blocks": [asdict(b) for b in self.blocks], "uploads": self.uploads}
            tmp = self.root / "doc.json.tmp"
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.root / "doc.json")

    # ------------------------------------------------------------------ undo
    # Every change goes through _checkpoint() first. Snapshots are shallow (list copies): Page and Block objects
    # are never modified in place after creation - a change replaces the object - so old snapshots stay valid.
    UNDO_DEPTH = 50

    def _checkpoint(self) -> None:
        self._undo.append((list(self.pages), list(self.blocks), self.title))
        del self._undo[:-self.UNDO_DEPTH]

    def undo(self) -> bool:
        """Revert the last change (by the user or the agent). False if there is nothing to undo."""
        with self.lock:
            if not self._undo:
                return False
            self.pages, self.blocks, self.title = self._undo.pop()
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
    def add_page(self, after: Optional[int] = None, grid: bool = False) -> int:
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

    def add_upload(self, name: str, data: bytes) -> Dict[str, Any]:
        """Store a file; PDFs and images become pages (replacing a still-empty first blank page)."""
        import fitz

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
            new: List[Page] = []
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

    def background_png(self, i: int) -> Optional[Path]:
        """Rendered background of page i (None for blank pages)."""
        import fitz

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
        import fitz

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
        import fitz

        from ..flow import draw_grid

        doc = fitz.open()
        for p in self.pages:
            self._place(doc, p)
            if p.kind == "blank" and p.grid:
                draw_grid(doc[-1])
        return doc

    # ------------------------------------------------------------------ reading
    def describe(self) -> Dict[str, Any]:
        """What the agent sees: pages (text excerpt + writable zones for PDF pages), blocks, uploads."""
        import fitz

        from ..pdf_layout import detect_pdf_writable_regions

        pages = []
        zones_cache: Dict[str, list] = {}
        for i, p in enumerate(self.pages):
            d: Dict[str, Any] = {"page": i, "kind": p.kind, "size": [round(p.w), round(p.h)]}
            if p.kind == "pdf":
                path = str(self.root / "uploads" / p.source)
                d["source"] = f"{p.source} p{p.src_page + 1}"
                txt = fitz.open(path)[p.src_page].get_text().strip()
                d["text"] = txt[:1500] + ("..." if len(txt) > 1500 else "") if txt else "(no text layer: scanned or handwritten)"
                if path not in zones_cache:
                    zones_cache[path] = detect_pdf_writable_regions(path)
                pg = next((z for z in zones_cache[path] if z.get("page") == p.src_page), None)
                d["zones"] = [{"region": [round(z["x0"]), round(z["y0"]), round(z["x1"]), round(z["y1"])],
                               "below": z["after_text"]} for z in (pg or {}).get("zones", [])]
            elif p.kind == "image":
                d["source"] = p.source
                d["text"] = "(image page: no text extracted)"
            d["free_from_y"] = round(self.cursor(i))
            pages.append(d)
        blocks = [{"id": b.id, "page": b.page, "bbox": [round(v) for v in b.bbox],
                   "lines": [ln if isinstance(ln, str) else ln.get("t", "") for ln in b.lines]} for b in self.blocks]
        return {"title": self.title, "pages": pages, "blocks": blocks, "uploads": self.uploads,
                "units": "pt, origin top-left, y down"}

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
            from ..flow import _Builder

            self._builder = _Builder({"fontsize": self._cfg["fontsize"], "seed": self._cfg["seed"],
                                      "layout": self._cfg["layout"]})
        return self._builder

    def write(self, lines: List[Any], page: Optional[int] = None, region: Optional[List[float]] = None) -> Tuple[Block, Dict[str, Any]]:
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
            strokes: List[dict] = []
            items = [("w", i, s) for i, s in enumerate(lines)]
            rem = b.fill(items, region, page, strokes)
            written = len(lines) - len(rem)
            if not strokes:
                raise ValueError("nothing fits in that region: use a lower region, another page, or add_page")
            from ..layout_apply import bbox as ink_bbox

            for s in strokes:
                s["page"] = page
            bb = list(ink_bbox(strokes))
            self._checkpoint()
            blk = Block(uuid.uuid4().hex[:6], page, [float(v) for v in region], list(lines[:written]), bb,
                        [_jsonable(s) for s in strokes])
            self.blocks.append(blk)
            self.save()
            missing = {k: v - before.get(k, 0) for k, v in b.bank.missing.items() if v > before.get(k, 0)}
            report = {"block": blk.id, "page": page, "bbox": [round(v) for v in bb], "lines_written": written,
                      "not_written": [ln for _, _, ln in rem],
                      "warn": {k: v for k, v in {"missing": missing, "shrunk": b.warn["shrunk"],
                                                 "stripped": b.warn["stripped"]}.items() if v}}
            return blk, report

    def erase(self, block_id: str) -> Block:
        with self.lock:
            blk = next((b for b in self.blocks if b.id == block_id), None)
            if blk is None:
                raise KeyError(f"no block {block_id!r}")
            self._checkpoint()
            self.blocks = [b for b in self.blocks if b is not blk]
            self.save()
            return blk

    def move(self, block_id: str, dx: float, dy: float, page: Optional[int] = None) -> Block:
        """Shift a block by (dx, dy) pt, optionally onto another page (same coordinates there)."""
        from ..pdf_layout import shift_stroke_xy

        with self.lock:
            i = next((k for k, b in enumerate(self.blocks) if b.id == block_id), None)
            if i is None:
                raise KeyError(f"no block {block_id!r}")
            b = self.blocks[i]
            page = b.page if page is None else page
            if not 0 <= page < len(self.pages):
                raise ValueError(f"page {page} out of range")
            self._checkpoint()
            strokes = [_jsonable(shift_stroke_xy(s, dx, dy)) for s in b.strokes]
            nb = replace(b, page=page, strokes=strokes, bbox=[b.bbox[0] + dx, b.bbox[1] + dy, b.bbox[2] + dx, b.bbox[3] + dy],
                         region=[b.region[0] + dx, b.region[1] + dy, b.region[2] + dx, b.region[3] + dy])
            self.blocks = self.blocks[:i] + [nb] + self.blocks[i + 1:]
            self.save()
            return nb

    def ui_block(self, b: Block) -> Dict[str, Any]:
        return {"id": b.id, "page": b.page, "bbox": [round(v, 1) for v in b.bbox],
                "paths": [[stroke_path(s), round(s.get("width", 0.6), 3), s.get("dur_ms", 150)] for s in b.strokes]}

    def ui_state(self) -> Dict[str, Any]:
        with self.lock:
            return {"title": self.title,
                    "pages": [{"kind": p.kind, "w": p.w, "h": p.h, "grid": p.grid, "label": p.source or ""} for p in self.pages],
                    "blocks": [self.ui_block(b) for b in self.blocks]}

    def render_png(self, i: int, region: Optional[List[float]] = None, labels: bool = True,
                   max_px: int = 1500) -> bytes:
        """Page i as the user sees it (background + ink), optionally cropped to region (pt). labels: each block's
        id in small gray at its top-right corner, so a viewer can refer to blocks."""
        import fitz

        from ..flow import draw_grid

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
                    sh.finish(color=(0.07, 0.07, 0.07), width=max(0.55, st.get("width", 0.6) * 1.5),
                              lineCap=1, lineJoin=1, closePath=False)
                if labels:
                    sh.insert_text(fitz.Point(b.bbox[2] + 2, b.bbox[1] + 5), b.id, fontsize=5, color=(0.55, 0.55, 0.55))
            sh.commit()
            clip = fitz.Rect(*region) & pg.rect if region else pg.rect
            zoom = min(4.0, max_px / max(clip.width, clip.height))
            return pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip).tobytes("png")

    # ------------------------------------------------------------------ export
    def export_ntb(self, out: Path, title: Optional[str] = None) -> Dict[str, Any]:
        from ..ntb_codec import write_ntb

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
