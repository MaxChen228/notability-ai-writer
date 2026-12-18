"""Plan-driven page builder: LaTeX lines -> regions on a worksheet PDF -> native .ntb + previews.

Plan schema (JSON; relative paths resolve against the plan file's directory):
{
  "title": str,                      # Notability note title
  "out": str = "<plan stem>.ntb",    # output .ntb path
  "folder": str = "Handwriting AI",  # Notability folder used by `nbw publish`
  "src_pdf": str | null,             # worksheet to write on (pages kept as background)
  "compose": [{"images": [{"path", "width_pt", "x"?}]}] | null,  # OR: build pages from images
  "grid_blank": bool = false,        # grid on composed / continuation pages
  "fontsize": 13.0, "seed": int,
  "layout": bool | str = false,      # apply the user's layout bank (true = data/layout_fit/layout_bank.json, or a path)
  "redact":  [{"page", "rect": [x0,y0,x1,y1]}],                      # white-out (removes ink/text)
  "overlay": [{"page", "from_pdf", "from_page", "rect"}],            # paste a clip of another PDF
  "flows":   [{"page", "region": [x0,y0,x1,y1] | "below", "label",  # "below" = under composed images
               "lines": [str | {"t": str, "box": bool, "indent": pt, "fs": pt}]}]
}
Lines that do not fit a region spill onto inserted blank pages headed "(<label> cont.)".
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import fitz
from PIL import Image, ImageDraw

from notability_ai.handwriting.layout_stats import BANK, LayoutBank
from notability_ai.handwriting.ntb_codec import write_ntb
from notability_ai.handwriting.renderer import render_ntb_page_hq
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.handwriting.strokes import shift_stroke_xy
from notability_ai.handwriting.tex_box_engine import SUPPORTED_ENVS, layout_latex_line_texbox
from notability_ai.paths import CARD

W, H = 612.0, 792.0
BLANK_REGION = [62.0, 58.0, W - 50.0, H - 48.0]
SHRINK_WARN = 0.92
# Tokens the card cannot write (until the user practises them); stripped before layout and reported.
_STRIP = [(re.compile(r"(?:\\ )*\\#"), r"\#")]


def _abs(base: Path, p: str | None) -> str | None:
    if not p:
        return p
    q = Path(p).expanduser()
    return str(q if q.is_absolute() else (base / q).resolve())


def draw_grid(page) -> None:
    col = (0.74, 0.83, 0.94)
    x = 18.0
    while x < W:
        page.draw_line((x, 0), (x, H), color=col, width=0.5)
        x += 36.0
    y = 18.0
    while y < H:
        page.draw_line((0, y), (W, y), color=col, width=0.5)
        y += 36.0


def _compose_pdf(compose: list[dict], grid: bool):
    doc = fitz.open()
    bottoms = []
    for pg in compose:
        page = doc.new_page(width=W, height=H)
        if grid:
            draw_grid(page)
        y = 40.0
        for im in pg.get("images", []):
            pix = fitz.Pixmap(im["path"])
            wpt = float(im.get("width_pt", 470.0))
            hpt = wpt * pix.height / pix.width
            x0 = float(im.get("x", 70.0))
            page.draw_rect(fitz.Rect(x0 - 4, y - 4, x0 + wpt + 4, y + hpt + 4), color=None, fill=(1, 1, 1))
            page.insert_image(fitz.Rect(x0, y, x0 + wpt, y + hpt), filename=im["path"])
            y += hpt + 6.0
        bottoms.append(y)
    return doc, bottoms


DEFAULT_VARIABILITY = 0.35  # share of the user's per-instance spread added to the layout medians (layout_eval.sweep)


def _load_layout(spec, base: Path):
    """Plan `layout`: false/None -> engine layout; true -> default bank; str -> bank path. Missing bank = error."""
    if not spec:
        return None
    path = BANK if spec is True else Path(_abs(base, spec))
    if not path.exists():
        raise ValueError(f"layout bank not found: {path} (run `nbw fit-layout` then `nbw layout-stats`)")
    return LayoutBank.load(path)


class Builder:
    def __init__(self, plan: dict, base: Path = Path(".")):
        self.fs0 = float(plan.get("fontsize", 13.0))
        seed = int(plan.get("seed", 20261210))
        self.rng = random.Random(seed)
        self.bank = LosslessPersonalBank(str(CARD), seed=seed)
        self.layout = _load_layout(plan.get("layout", False), base)
        if self.layout is not None:
            self.layout.variability = float(plan.get("layout_variability", DEFAULT_VARIABILITY))
        self.warn: dict[str, Any] = {"missing": {}, "shrunk": [], "stripped": [], "overflow": []}

    def line(self, spec, label: str, idx: int, x0, x1, base_y, page_idx) -> tuple[list, tuple, float]:
        if isinstance(spec, str):
            spec = {"t": spec}
        fs = float(spec.get("fs", self.fs0))
        indent = float(spec.get("indent", 0.0))
        tex = spec["t"]
        for rx, name in _STRIP:
            if name.lstrip("\\") in self.bank.bank:  # the user has practised it: write it, do not strip
                continue
            if rx.search(tex):
                tex = rx.sub("", tex)
                self.warn["stripped"].append(f"{label}#{idx}:{name}")
        # The engine splits at top-level \left; a dangling "\ " before it breaks mathtext.
        tex = re.sub(r"(?:\\ )+\s*(?=\\left)", "", tex)
        for _m in re.finditer(r"\\begin\{([a-zA-Z*]+)\}", tex):  # teach, don't explode inside the parser
            _env = _m.group(1).rstrip("*")
            if _env not in SUPPORTED_ENVS:
                raise ValueError(
                    f"[{label} line {idx}] unsupported environment '{_m.group(1)}': write it as plain lines "
                    f"(one row per line) or use one of {', '.join(sorted(SUPPORTED_ENVS))}. Nothing was written."
                )
        stats: dict = {}
        try:
            sts, bb, _ = layout_latex_line_texbox(
                latex=tex,
                start_x=x0 + 6.0 + indent,
                baseline_y=base_y,
                bank=self.bank,
                rng=self.rng,
                fontsize=fs,
                max_width=(x1 - x0) - 12.0 - indent,
                box_final=bool(spec.get("box", False)),
                page_idx=page_idx,
                stats=stats,
                layout=self.layout,
            )
        except Exception as e:  # surface the offending line instead of a stack trace (first NON-EMPTY detail line)
            _detail = next((ln.strip() for ln in str(e).splitlines() if ln.strip()), "")
            raise ValueError(f"[{label} line {idx}] {type(e).__name__}: {_detail[:160]} :: {spec['t']}") from None
        if stats.get("scale", 1.0) < SHRINK_WARN:
            self.warn["shrunk"].append(f"{label}#{idx}:x{stats['scale']:.2f}")
        return sts, bb, fs

    def fill(self, items: list[tuple[str, int, Any]], region, page_idx, out: list, force_first: bool = False) -> list[tuple[str, int, Any]]:
        """Lay items top-down into region; return the ones that did not fit."""
        x0, y0, x1, y1 = region
        prev_bottom, cur_y = y0, y0 + 18.0
        rem = list(items)
        while rem:
            label, idx, spec = rem[0]
            sts, bb, fs = self.line(spec, label, idx, x0, x1, cur_y, page_idx)
            if bb[1] < prev_bottom + 8.0:
                dy = prev_bottom + 8.0 - bb[1]
                sts = [shift_stroke_xy(s, 0.0, dy) for s in sts]
                bb = (bb[0], bb[1] + dy, bb[2], bb[3] + dy)
                cur_y += dy
            if bb[3] > y1 and not (force_first and prev_bottom == y0):  # blank pages always take >= 1 line
                break
            out.extend(sts)
            rem.pop(0)
            prev_bottom = bb[3]
            cur_y = max(cur_y + fs * 1.9, prev_bottom + 17.0)
        return rem


def build(plan_path: str, out: str | None = None, previews: bool = True) -> dict[str, Any]:
    plan_file = Path(plan_path).expanduser().resolve()
    base = plan_file.parent
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    out_ntb = Path(_abs(base, out or plan.get("out") or plan_file.with_suffix(".ntb").name))
    b = Builder(plan, base)
    grid = bool(plan.get("grid_blank", False))

    flows = [dict(f) for f in plan["flows"]]
    if plan.get("compose"):
        comp = [{**pg, "images": [{**im, "path": _abs(base, im["path"])} for im in pg.get("images", [])]} for pg in plan["compose"]]
        src, bottoms = _compose_pdf(comp, grid)
        for f in flows:
            if f.get("region") == "below":
                f["region"] = [62.0, bottoms[f["page"]] + 4.0, W - 40.0, H - 40.0]
    elif plan.get("src_pdf"):
        src = fitz.open(_abs(base, plan["src_pdf"]))
    else:
        raise ValueError('plan needs `src_pdf` (worksheet) or `compose` (pages from images; [{"images": []}] = blank page)')
    bad = [f.get("label", i) for i, f in enumerate(flows) if not 0 <= int(f["page"]) < len(src)]
    if bad:
        raise ValueError(f"flow page out of range (pages are 0-based, document has {len(src)}): {bad}")

    for rd in plan.get("redact", []):
        pg = src[rd["page"]]
        pg.add_redact_annot(fitz.Rect(*rd["rect"]), fill=(1, 1, 1))
        pg.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    for ov in plan.get("overlay", []):
        od = fitz.open(_abs(base, ov["from_pdf"]))
        r = fitz.Rect(*ov["rect"])
        src[ov["page"]].show_pdf_page(r, od, ov["from_page"], clip=r)

    by_page: dict[int, list[dict]] = {}
    for f in flows:
        by_page.setdefault(f["page"], []).append(f)

    out_pages: list[tuple] = []
    strokes: dict[int, list] = {}
    for sp in range(len(src)):
        out_pages.append(("src", sp))
        cur = len(out_pages) - 1
        pending: list[tuple[str, list]] = []
        for f in by_page.get(sp, []):
            label = f.get("label", "")
            items = [(label, i, s) for i, s in enumerate(f["lines"])]
            rem = b.fill(items, f["region"], cur, strokes.setdefault(cur, []))
            if rem:
                pending.append((label, rem))
        while pending:
            out_pages.append(("blank",))
            cur = len(out_pages) - 1
            b.warn["overflow"].append(f"{','.join(l for l, _ in pending)}->p{cur + 1}")
            items = []
            for label, rem in pending:
                head = [(label, -1, {"t": r"\text{(" + label + r" cont.)}", "fs": b.fs0 * 0.9})] if label else []
                items += head + rem
            rem = b.fill(items, BLANK_REGION, cur, strokes.setdefault(cur, []), force_first=True)
            nxt: dict[str, list] = {}
            for it in rem:
                if it[1] >= 0:
                    nxt.setdefault(it[0], []).append(it)
            pending = list(nxt.items())

    out_doc = fitz.open()
    for p in out_pages:
        if p[0] == "src":
            out_doc.insert_pdf(src, from_page=p[1], to_page=p[1])
        else:
            np_ = out_doc.new_page(width=W, height=H)
            if grid:
                draw_grid(np_)
    out_ntb.parent.mkdir(parents=True, exist_ok=True)
    bg_pdf = out_ntb.with_suffix(".bg.pdf")
    out_doc.save(str(bg_pdf), garbage=4, deflate=True)

    all_strokes = []
    for pi, sts in strokes.items():
        for s in sts:
            s["page"] = pi
        all_strokes.extend(sts)
    info = write_ntb(str(out_ntb), str(bg_pdf), plan["title"], all_strokes)
    res: dict[str, Any] = {"ntb": str(out_ntb), "pages": len(out_pages), "strokes": info["num_strokes"]}
    if previews:
        pdir = out_ntb.with_suffix("")
        pdir.mkdir(exist_ok=True)
        for old in pdir.glob("p*.png"):
            old.unlink()
        pngs = []
        for pi in range(len(out_pages)):
            png = pdir / f"p{pi + 1}.png"
            render_ntb_page_hq(str(out_ntb), str(bg_pdf), pi, out_png=str(png))
            pngs.append(png)
        res["sheet"] = str(contact_sheet(pngs, pdir / "sheet.png"))
        res["previews"] = str(pdir / "p<N>.png")
    b.warn["missing"] = dict(b.bank.missing)
    res["warn"] = {k: v for k, v in b.warn.items() if v}
    return res


def contact_sheet(pngs: list[Path], out: Path, cols: int = 3, thumb_w: int = 560) -> Path:
    """Tile page previews into one image so a whole document is reviewed in a single read."""
    ims = [Image.open(p).convert("RGB") for p in pngs]
    th = int(thumb_w * ims[0].height / ims[0].width)
    rows = (len(ims) + cols - 1) // cols
    c = min(cols, len(ims))
    sheet = Image.new("RGB", (c * thumb_w + (c - 1) * 8, rows * th + (rows - 1) * 8), (90, 90, 90))
    d = ImageDraw.Draw(sheet)
    for i, im in enumerate(ims):
        x, y = (i % cols) * (thumb_w + 8), (i // cols) * (th + 8)
        sheet.paste(im.resize((thumb_w, th), Image.LANCZOS), (x, y))
        d.rectangle([x, y, x + 34, y + 20], fill=(200, 30, 30))
        d.text((x + 6, y + 4), f"p{i + 1}", fill=(255, 255, 255))
    sheet.save(out)
    return out
