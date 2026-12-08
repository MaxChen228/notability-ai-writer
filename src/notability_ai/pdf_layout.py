"""
pdf_layout.py — Stage 1 (PyMuPDF Blank-Zone Detector) & Stage 3 (2D LaTeX Box-Tree Layout
with Collision-Free Horizontal Kerning & Right-Margin Auto-Fit Guard).
"""
import math
import random
import re
from typing import Any, Callable, Dict, List, Tuple

import fitz
from matplotlib._mathtext import Parser, StixFonts, ship
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import LoadFlags


def detect_pdf_writable_regions(pdf_path: str) -> List[Dict[str, Any]]:
    doc = fitz.open(pdf_path)
    out = []
    for pno, page in enumerate(doc):
        W, H = page.rect.width, page.rect.height
        blocks = page.get_text("dict")["blocks"]
        drawings = page.get_drawings()

        inline = []
        occupied = []
        for b in blocks:
            if b["type"] != 0:
                continue
            txt = " ".join("".join(s["text"] for s in l["spans"]) for l in b["lines"]).strip()
            if not txt:
                continue
            x0, y0, x1, y1 = b["bbox"]
            if y0 > H - 65 and re.fullmatch(r"\d+", txt):
                continue
            occupied.append((y0, y1, txt))
            for l in b["lines"]:
                for s in l["spans"]:
                    stxt = s["text"].strip()
                    if stxt in ("Name:", "ID:", "Department:"):
                        sx0, sy0, sx1, sy1 = s["bbox"]
                        inline.append({
                            "label": stxt.rstrip(":"),
                            "label_x0": sx0,
                            "x0": sx1 + 5,
                            "y_base": sy1 - 1,
                            "y0": sy0 - 7,
                            "y1": sy1 + 2,
                        })

        inline.sort(key=lambda d: d["x0"])
        for i, ib in enumerate(inline):
            ib["x1"] = (inline[i + 1]["label_x0"] - 10) if i + 1 < len(inline) else (W - 55)

        for d in drawings:
            r = d["rect"]
            if r.height > 15 and r.width > 100:
                occupied.append((r.y0, r.y1, "[frame]"))

        occupied.sort(key=lambda x: x[0])
        merged = []
        for y0, y1, txt in occupied:
            if merged and y0 <= merged[-1][1] + 6:
                merged[-1][1] = max(merged[-1][1], y1)
                merged[-1][2].append(txt)
            else:
                merged.append([y0, y1, [txt]])

        zones = []
        for i in range(len(merged)):
            gy0 = merged[i][1] + 8
            gy1 = (merged[i + 1][0] - 8) if i + 1 < len(merged) else (H - 52)
            if gy1 - gy0 >= 55:
                zones.append({
                    "page": pno,
                    "x0": 62.0,
                    "y0": gy0,
                    "x1": W - 50.0,
                    "y1": gy1,
                    "h": gy1 - gy0,
                    "after_text": " | ".join(merged[i][2])[:140],
                })
        out.append({"page": pno, "size": (W, H), "inline_blanks": {ib["label"]: ib for ib in inline}, "zones": zones})
    doc.close()
    return out


_mt_parser = Parser()
_mt_fonts = StixFonts(FontProperties(size=18.0), LoadFlags.NO_HINTING)


def shift_stroke_x(st: Dict[str, Any], dx: float) -> Dict[str, Any]:
    if abs(dx) < 1e-4:
        return st
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        return {**st, "raw_bezier": (ox + dx, oy, cmds)}
    return {**st, "pts": [(x + dx, y, w) for x, y, w in st["pts"]]}


def synthesize_hand_rule(x1: float, y1: float, x2: float, y2: float, rng: random.Random) -> List[Tuple[float, float, float]]:
    n = max(5, int(math.hypot(x2 - x1, y2 - y1) / 5.0))
    bow = rng.uniform(-1.0, 1.0)
    tilt = rng.uniform(-0.7, 0.7)
    pts = []
    for i in range(n + 1):
        t = i / n
        w = 0.68 + 0.65 * math.sin(math.pi * (0.15 + 0.7 * t))
        pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t + bow * math.sin(math.pi * t) + tilt * (t - 0.5), w))
    return pts


def synthesize_answer_box(x0: float, y0: float, x1: float, y1: float, rng: random.Random) -> List[List[Tuple[float, float, float]]]:
    x0 -= 6.0; x1 += 6.0; y0 -= 5.0; y1 += 5.0
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = []
    for i in range(4):
        p0, p1 = corners[i], corners[i + 1]
        bow = rng.uniform(-0.9, 0.9)
        pts = []
        for k in range(9):
            t = k / 8
            w = 0.70 + 0.55 * math.sin(math.pi * (0.15 + 0.7 * t))
            pts.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t + bow * math.sin(math.pi * t), w))
        out.append(pts)
    return out


def layout_latex_line_with_backend(
    latex: str,
    start_x: float,
    baseline_y: float,
    glyph_placer: Callable,
    rng: random.Random,
    fontsize: float = 15.0,
    max_width: float = 475.0,
    x_spread: float = 1.32,
    box_final: bool = False,
    page_idx: int = 0,
):
    """
    Stage 3 unified 2D LaTeX layout driver:
    Takes ANY pluggable `glyph_placer(ch, gx, g_base_y, fs, adv, ymax, ymin, line_slope)`
    (Route 1 lossless bank OR Route 2 generative model), applies humanization + collision sweep + margin guard.
    """
    box = _mt_parser.parse(f"${latex}$", _mt_fonts, fontsize, dpi=72)
    if box.width * x_spread > max_width:
        fontsize *= max_width / (box.width * x_spread)
        box = _mt_parser.parse(f"${latex}$", _mt_fonts, fontsize, dpi=72)
    shipped = ship(box)

    line_slope = rng.uniform(-0.008, 0.005)
    wave_amp = rng.uniform(0.5, 1.2)
    wave_freq = rng.uniform(0.014, 0.020)
    wave_phase = rng.uniform(0, 6.28)

    placed = []
    for ox, oy, info in shipped.glyphs:
        sym = chr(info.num)
        fs = info.fontsize
        adv = max(fs * 0.42, info.metrics.advance) * x_spread
        ox_s = ox * x_spread
        drift_y = ox_s * math.tan(line_slope) + wave_amp * math.sin(ox_s * wave_freq + wave_phase)
        gx = start_x + ox_s
        g_base_y = baseline_y + (oy - box.height) + drift_y
        sts, bb = glyph_placer(sym, gx, g_base_y, fs, adv, info.metrics.ymax, info.metrics.ymin, line_slope)
        for s in sts:
            s["page"] = page_idx
        placed.append({"x_key": ox_s, "strokes": sts, "bb": list(bb)})

    # Collision-free horizontal sweep
    placed.sort(key=lambda it: it["x_key"])
    cum_shift = 0.0
    for i, item in enumerate(placed):
        if cum_shift > 0:
            item["strokes"] = [shift_stroke_x(s, cum_shift) for s in item["strokes"]]
            item["bb"][0] += cum_shift; item["bb"][2] += cum_shift
        extra = 0.0
        for prev in placed[max(0, i - 4):i]:
            y_ov = min(item["bb"][3], prev["bb"][3]) - max(item["bb"][1], prev["bb"][1])
            min_h = min(item["bb"][3] - item["bb"][1], prev["bb"][3] - prev["bb"][1])
            if y_ov > 0.25 * max(1.0, min_h):
                needed = (prev["bb"][2] + 1.6) - item["bb"][0]
                if needed > extra:
                    extra = needed
        if extra > 0:
            item["strokes"] = [shift_stroke_x(s, extra) for s in item["strokes"]]
            item["bb"][0] += extra; item["bb"][2] += extra
            cum_shift += extra

    all_strokes = []
    minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
    for item in placed:
        all_strokes.extend(item["strokes"])
        minx = min(minx, item["bb"][0]); miny = min(miny, item["bb"][1])
        maxx = max(maxx, item["bb"][2]); maxy = max(maxy, item["bb"][3])

    for rx1, ry1, rx2, ry2 in shipped.rects:
        x1_s, x2_s = rx1 * x_spread, rx2 * x_spread
        frac_items = [it for it in placed if (x1_s - 4.0) <= it["x_key"] <= (x2_s + 4.0)]
        fx1 = (min(it["bb"][0] for it in frac_items) - 3.0) if frac_items else (start_x + x1_s - 2.0)
        fx2 = (max(it["bb"][2] for it in frac_items) + 3.0) if frac_items else (start_x + x2_s + 2.0)
        mid_y = baseline_y + (0.5 * (ry1 + ry2) - box.height)
        d1 = x1_s * math.tan(line_slope) + wave_amp * math.sin(x1_s * wave_freq + wave_phase)
        d2 = x2_s * math.tan(line_slope) + wave_amp * math.sin(x2_s * wave_freq + wave_phase)
        all_strokes.append({"page": page_idx, "pts": synthesize_hand_rule(fx1, mid_y + d1, fx2, mid_y + d2, rng), "width": 0.5977})
        minx = min(minx, fx1); maxx = max(maxx, fx2)

    if box_final and minx < maxx:
        for pts in synthesize_answer_box(minx, miny, maxx, maxy, rng):
            all_strokes.append({"page": page_idx, "pts": pts, "width": 0.5977})
            maxx = max(maxx, max(p[0] for p in pts))

    # Post-sweep right-margin safety auto-fit
    cur_w = maxx - start_x
    if cur_w > max_width and cur_w > 1.0:
        sf = max_width / cur_w
        shrunk = []
        for st in all_strokes:
            if "raw_bezier" in st:
                ox, oy, cmds = st["raw_bezier"]
                nox = start_x + (ox - start_x) * sf
                noy = baseline_y + (oy - baseline_y) * sf
                ncmds = [
                    ("M", c[1] * sf, c[2] * sf, c[3]) if c[0] == "M"
                    else ("C", c[1] * sf, c[2] * sf, c[3] * sf, c[4] * sf, c[5] * sf, c[6] * sf, c[7])
                    for c in cmds
                ]
                shrunk.append({**st, "raw_bezier": (nox, noy, ncmds)})
            else:
                shrunk.append({**st, "pts": [(start_x + (x - start_x) * sf, baseline_y + (y - baseline_y) * sf, w) for x, y, w in st["pts"]]})
        all_strokes = shrunk
        minx = start_x + (minx - start_x) * sf; maxx = start_x + (maxx - start_x) * sf
        miny = baseline_y + (miny - baseline_y) * sf; maxy = baseline_y + (maxy - baseline_y) * sf

    return all_strokes, (minx, miny, maxx, maxy), box.height + box.depth
