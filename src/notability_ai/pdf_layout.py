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


def shift_stroke_xy(st: Dict[str, Any], dx: float, dy: float = 0.0) -> Dict[str, Any]:
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return st
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        return {**st, "raw_bezier": (ox + dx, oy + dy, cmds)}
    return {**st, "pts": [(x + dx, y + dy, w) for x, y, w in st["pts"]]}


def shift_stroke_x(st: Dict[str, Any], dx: float) -> Dict[str, Any]:
    return shift_stroke_xy(st, dx, 0.0)


def _shift_item(item: Dict[str, Any], dx: float, dy: float = 0.0):
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return
    item["strokes"] = [shift_stroke_xy(s, dx, dy) for s in item["strokes"]]
    item["bb"][0] += dx
    item["bb"][2] += dx
    item["bb"][1] += dy
    item["bb"][3] += dy


def _union_bb(items: List[Dict[str, Any]]) -> List[float]:
    return [
        min(it["bb"][0] for it in items),
        min(it["bb"][1] for it in items),
        max(it["bb"][2] for it in items),
        max(it["bb"][3] for it in items),
    ]


def _sweep_items_collision_free(items: List[Dict[str, Any]], min_gap: float = 2.0):
    """
    Left-to-right collision sweep:
      - Vertically stacked limits (same x_key column within 3.5pt, e.g. _0^\\infty):
        separate VERTICALLY so upper & lower limits never collide.
      - Horizontally sequential glyphs / rigid fraction blocks:
        enforce >= `min_gap` pt (+ extra operator breathing room around =, +, -, =>)
        whenever vertical bands overlap.
    """
    if len(items) <= 1:
        return
    WIDE_OPS = {"=", "⇒", "→", "≤", "≥", "≠", "<", ">"}
    MED_OPS = {"+", "-", "±"}
    items.sort(key=lambda it: (it["x_key"], it["bb"][1]))
    cum_shift = 0.0
    for i, item in enumerate(items):
        if cum_shift > 0:
            _shift_item(item, cum_shift, 0.0)
        extra_x = 0.0
        cur_sym = item.get("sym", "")
        for prev in items[max(0, i - 10):i]:
            prev_sym = prev.get("sym", "")
            # Check if intentionally vertically stacked at same x column (e.g. integral/sum limits _0^\infty):
            # MUST have genuinely different y_key (>= 5pt apart), NEVER normal same-line neighbors!
            if (
                not item.get("is_block")
                and not prev.get("is_block")
                and abs(item["x_key"] - prev["x_key"]) <= 3.5
                and abs(item.get("y_key", 0.0) - prev.get("y_key", 0.0)) >= 5.0
            ):
                y_ov = min(item["bb"][3], prev["bb"][3]) - max(item["bb"][1], prev["bb"][1])
                if y_ov > -2.5:
                    if item["bb"][1] >= prev["bb"][1]:
                        _shift_item(item, 0.0, (prev["bb"][3] + 3.0) - item["bb"][1])
                    else:
                        _shift_item(item, 0.0, (prev["bb"][1] - 3.0) - item["bb"][3])
                continue
            y_ov = min(item["bb"][3], prev["bb"][3]) - max(item["bb"][1], prev["bb"][1])
            min_h = min(item["bb"][3] - item["bb"][1], prev["bb"][3] - prev["bb"][1])
            if y_ov > 0.10 * max(1.0, min_h):
                gap = min_gap
                if cur_sym in WIDE_OPS or prev_sym in WIDE_OPS:
                    gap = max(gap, 4.8)
                elif cur_sym in MED_OPS or prev_sym in MED_OPS:
                    gap = max(gap, 3.0)
                elif item.get("is_block") or prev.get("is_block"):
                    gap = max(gap, 3.5)
                needed = (prev["bb"][2] + gap) - item["bb"][0]
                if needed > extra_x:
                    extra_x = needed
        if extra_x > 0:
            _shift_item(item, extra_x, 0.0)
            cum_shift += extra_x


def synthesize_hand_rule(x1: float, y1: float, x2: float, y2: float, rng: random.Random) -> List[Tuple[float, float, float]]:
    """
    Organic hand-drawn horizontal stroke (fraction bar, radical overbar, underline):
    Uses sqrt(length)-scaled forearm-sliding low-frequency waves so even 400pt-wide fraction bars
    have authentic human wrist drift & asymmetric pen-down -> firm middle -> light lift-off pressure!
    """
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length  # unit normal
    n = max(8, min(44, int(length / 5.0)))
    scale_len = math.sqrt(max(0.5, length / 55.0))
    # Gentle primary wrist arc + slight upward/downward natural drift + 2-harmonic forearm slide
    bow = rng.uniform(-1.55, 1.55) * min(2.8, scale_len)
    tilt = rng.uniform(-1.8, 1.4) * min(2.6, scale_len)
    wob1_a = rng.uniform(0.35, 0.82) * min(2.2, scale_len)
    wob1_f = rng.uniform(1.9, 3.2)
    wob1_p = rng.uniform(0.0, 2.0 * math.pi)
    wob2_a = rng.uniform(0.18, 0.45) * min(1.8, max(0.0, (length - 90.0) / 110.0))
    wob2_f = rng.uniform(3.8, 5.4)
    wob2_p = rng.uniform(0.0, 2.0 * math.pi)
    sx = rng.uniform(-0.9, 0.9)
    ex = rng.uniform(-0.8, 1.4)
    pts = []
    for i in range(n + 1):
        t = i / n
        env = math.sin(math.pi * t)
        perp = (
            bow * env
            + tilt * (t - 0.5)
            + wob1_a * math.sin(wob1_f * math.pi * t + wob1_p) * env
            + wob2_a * math.sin(wob2_f * math.pi * t + wob2_p) * env
        )
        px = x1 + sx * (1.0 - t) + (dx + ex) * t + nx * perp
        py = y1 + dy * t + ny * perp
        # Asymmetric real Apple Pencil pressure: firm landing -> rich body -> light flick lift-off
        if t < 0.14:
            p_env = 0.84 + 0.28 * (t / 0.14)
        elif t > 0.82:
            p_env = 1.12 - 0.42 * ((t - 0.82) / 0.18)
        else:
            p_env = 1.10 + 0.08 * math.sin(2.5 * math.pi * t + wob1_p)
        w = p_env + rng.uniform(-0.04, 0.04)
        pts.append((px, py, max(0.55, w)))
    return pts


def synthesize_answer_box(x0: float, y0: float, x1: float, y1: float, rng: random.Random) -> List[List[Tuple[float, float, float]]]:
    x0 -= 6.0; x1 += 6.0; y0 -= 5.0; y1 += 5.0
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = []
    for i in range(4):
        p0, p1 = corners[i], corners[i + 1]
        out.append(synthesize_hand_rule(p0[0], p0[1], p1[0], p1[1], rng))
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
        placed.append({
            "x_key": ox_s, "y_key": oy - box.height, "sym": sym,
            "strokes": sts, "bb": list(bb), "is_block": False,
        })

    # Attach combining accents (\vec -> U+20D7) strictly onto their host LETTER so they never latch onto `=` or `)`!
    accents = [it for it in placed if it["sym"] == "\u20d7"]
    non_accents = [it for it in placed if it["sym"] != "\u20d7"]
    for acc in accents:
        hosts = [
            h for h in non_accents
            if h["sym"].isalpha() and abs(h["x_key"] - acc["x_key"]) <= 18.0 and abs(h["y_key"] - acc["y_key"]) <= 12.0
        ]
        if hosts:
            host = min(hosts, key=lambda h: abs(h["x_key"] - acc["x_key"]))
            acx = 0.5 * (acc["bb"][0] + acc["bb"][2])
            hcx = 0.5 * (host["bb"][0] + host["bb"][2])
            _shift_item(acc, hcx - acx, (host["bb"][1] - 3.2) - acc["bb"][3])
            host["strokes"].extend(acc["strokes"])
            host["bb"] = [
                min(host["bb"][0], acc["bb"][0]),
                min(host["bb"][1], acc["bb"][1]),
                max(host["bb"][2], acc["bb"][2]),
                max(host["bb"][3], acc["bb"][3]),
            ]
        else:
            non_accents.append(acc)
    placed = non_accents

    # Recursive Rigid-Body 2D Assembly for Nested Fractions & Square-Root Radicals!
    # Processes narrowest horizontal bars first so inner fractions (e.g. v^2/c^2) become rigid blocks
    # that are cleanly swallowed into outer radicals (\sqrt{1 - v^2/c^2}) and outer fractions!
    h_rects = [
        (rx1, ry1, rx2, ry2)
        for (rx1, ry1, rx2, ry2) in shipped.rects
        if (rx2 - rx1) >= 4.0 and abs(ry2 - ry1) <= 3.5
    ]
    h_rects.sort(key=lambda r: (r[2] - r[0]))

    active_items: List[Dict[str, Any]] = list(placed)
    for rx1, ry1, rx2, ry2 in h_rects:
        x1_s, x2_s = rx1 * x_spread, rx2 * x_spread
        bar_cx_s = 0.5 * (x1_s + x2_s)
        bar_y_local = 0.5 * (ry1 + ry2) - box.height
        bar_drift = bar_cx_s * math.tan(line_slope) + wave_amp * math.sin(bar_cx_s * wave_freq + wave_phase)
        bar_y_abs = baseline_y + bar_y_local + bar_drift

        # Check FIRST if this horizontal bar is a Square-Root Overbar (has a `√` glyph immediately to its left!)
        sqrt_idx = None
        for idx_it, it in enumerate(active_items):
            sym_ch = it.get("sym", "")
            is_sqrt_glyph = (sym_ch == "√") or (ord(sym_ch[0]) >= 0xE000 if sym_ch else False)
            if is_sqrt_glyph and (x1_s - 22.0) <= it["x_key"] <= (x1_s + 3.0) and abs(it["y_key"] - bar_y_local) <= 36.0:
                sqrt_idx = idx_it
                break

        if sqrt_idx is not None:
            sqrt_item = active_items.pop(sqrt_idx)
            # Bound radicand vertically by the √ glyph's own height so it NEVER reaches down into an outer denominator!
            sqrt_h = max(14.0, sqrt_item["bb"][3] - sqrt_item["bb"][1])
            den_items, remaining = [], []
            for it in active_items:
                it_ymid = 0.5 * (it["bb"][1] + it["bb"][3])
                if (x1_s - 2.0) <= it["x_key"] <= (x2_s + 1.0) and bar_y_abs <= it_ymid <= (bar_y_abs + sqrt_h + 6.0):
                    den_items.append(it)
                else:
                    remaining.append(it)
            if den_items:
                _sweep_items_collision_free(den_items, min_gap=1.8)
                rbb = _union_bb(den_items)
                rad_top = rbb[1] - 3.8
                rad_bot = rbb[3] + 1.0
                rad_left = rbb[0] - 2.5
                rad_right = rbb[2] + 3.5
                hook_w = max(7.5, min(12.5, (rad_bot - rad_top) * 0.42))
                hx0 = rad_left - hook_w
                hy_mid = rad_top + 0.58 * (rad_bot - rad_top)
                sqrt_pts = [
                    (hx0, hy_mid + 1.0, 0.85),
                    (hx0 + 0.28 * hook_w, hy_mid - 0.5, 0.95),
                    (hx0 + 0.58 * hook_w, rad_bot, 1.15),
                    (rad_left, rad_top, 1.05),
                    (0.5 * (rad_left + rad_right), rad_top - 0.4, 0.98),
                    (rad_right, rad_top + 0.3, 0.85),
                ]
                rad_stroke = {"page": page_idx, "pts": sqrt_pts, "width": 0.58}
                block_strokes = [rad_stroke] + [s for it in den_items for s in it["strokes"]]
                ubb = [hx0, rad_top - 1.5, rad_right, rad_bot]
                remaining.append({
                    "x_key": 0.5 * (sqrt_item["x_key"] + x2_s),
                    "y_key": 0.5 * (rbb[1] + rbb[3]) - baseline_y,
                    "sym": "√",
                    "strokes": block_strokes,
                    "bb": ubb,
                    "is_block": True,
                })
                active_items = remaining
                continue
            else:
                active_items.append(sqrt_item)

        # Standard / Nested Fraction Assembly
        num_items, den_items, remaining = [], [], []
        for it in active_items:
            if (x1_s - 1.5) <= it["x_key"] <= (x2_s - 0.2) and abs(it["y_key"] - bar_y_local) <= 48.0:
                # Use exact matplotlib y_key relative to bar_y_local (immune to ascender/descender height!)
                if it["y_key"] < bar_y_local:
                    num_items.append(it)
                else:
                    den_items.append(it)
            else:
                remaining.append(it)

        # Standard / Nested Fraction Assembly
        _sweep_items_collision_free(num_items, min_gap=1.8)
        _sweep_items_collision_free(den_items, min_gap=1.8)

        target_cx = start_x + bar_cx_s
        num_w = den_w = 0.0
        if num_items:
            nbb = _union_bb(num_items)
            num_w = nbb[2] - nbb[0]
            dx_n = target_cx - 0.5 * (nbb[0] + nbb[2])
            dy_n = min(0.0, (bar_y_abs - 3.8) - nbb[3])
            for it in num_items:
                _shift_item(it, dx_n, dy_n)

        if den_items:
            dbb = _union_bb(den_items)
            den_w = dbb[2] - dbb[0]
            dx_d = target_cx - 0.5 * (dbb[0] + dbb[2])
            dy_d = max(0.0, (bar_y_abs + 4.2) - dbb[1])
            for it in den_items:
                _shift_item(it, dx_d, dy_d)

        frac_w = max(num_w, den_w, x2_s - x1_s) + 6.5
        fx1 = target_cx - 0.5 * frac_w
        fx2 = target_cx + 0.5 * frac_w
        d1 = (fx1 - start_x) * math.tan(line_slope)
        d2 = (fx2 - start_x) * math.tan(line_slope)
        bar_stroke = {
            "page": page_idx,
            "pts": synthesize_hand_rule(fx1, bar_y_abs + d1 - bar_drift * 0.2, fx2, bar_y_abs + d2 - bar_drift * 0.2, rng),
            "width": 0.58,
        }
        block_items = num_items + den_items
        block_strokes = [s for it in block_items for s in it["strokes"]] + [bar_stroke]
        if block_items:
            ubb = _union_bb(block_items)
            ubb[0] = min(ubb[0], fx1)
            ubb[2] = max(ubb[2], fx2)
            ubb[1] = min(ubb[1], bar_y_abs - 2.0)
            ubb[3] = max(ubb[3], bar_y_abs + 2.0)
        else:
            ubb = [fx1, bar_y_abs - 2.0, fx2, bar_y_abs + 2.0]
        remaining.append({
            "x_key": bar_cx_s,
            "y_key": bar_y_local,
            "sym": "/",
            "strokes": block_strokes,
            "bb": ubb,
            "is_block": True,
        })
        active_items = remaining

    mainline_blocks = active_items

    # Final collision-free horizontal sweep across mainline glyphs & rigid fraction blocks
    _sweep_items_collision_free(mainline_blocks, min_gap=2.0)

    all_strokes = []
    minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
    for item in mainline_blocks:
        all_strokes.extend(item["strokes"])
        minx = min(minx, item["bb"][0]); miny = min(miny, item["bb"][1])
        maxx = max(maxx, item["bb"][2]); maxy = max(maxy, item["bb"][3])

    if box_final and minx < maxx:
        for pts in synthesize_answer_box(minx, miny, maxx, maxy, rng):
            all_strokes.append({"page": page_idx, "pts": pts, "width": 0.58})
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
