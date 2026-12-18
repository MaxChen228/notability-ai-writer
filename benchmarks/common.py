"""Shared bank wrapper and vector-PDF drawing for the benchmark runners."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import fitz

from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.handwriting.symbols import SYMBOL_NAME_MAP
from notability_ai.paths import CARD

NATIVE_HANDLED = {
    "‖",
    "∬",
    "∮",
    "ħ",
    "\u20d7",
    "∏",
    "†",
    "∧",
    "⌣",
    "…",
    "⋯",
    "⋱",
    "⋮",
    "\ue0f0",
    ";",
    "¯",
    "˙",
    "¨",
    "^",
    "~",
    "}",
    "'",
    ",",
    ".",
    "·",
    "ρ",
    "η",
    "ψ",
    "Π",
    "Θ",
    "℘",
    "δ",
    "⊗",
    "⊕",
    "≪",
    "≫",
    "≻",
    "≺",
    "⪰",
    "⪯",
    "∖",
    "⇔",
    "□",
    "∴",
    "∵",
    "≅",
    "≃",
    "⊆",
    "∅",
    "∘",
    "⋆",
    "ℒ",
}


CARD_SEED = 20261209


def new_bank() -> InstrumentedBank:
    return InstrumentedBank(str(CARD), seed=CARD_SEED)


def save_pdf(doc: fitz.Document, path: Path) -> None:
    doc.save(str(path), deflate=True, garbage=4)


class InstrumentedBank(LosslessPersonalBank):
    def __init__(self, card_path: str, seed: int = 20261209):
        super().__init__(card_path, seed=seed)
        self.current_fallbacks: list[str] = []

    def make_glyph_placer(self, base_width: float = 0.56, scale_clamp=(0.14, 1.45), page_idx: int = 0):
        inner = super().make_glyph_placer(base_width=base_width, scale_clamp=scale_clamp, page_idx=page_idx)

        def _wrapped(sym: str, gx: float, g_base_y: float, fs: float, adv: float, ymax: float, ymin: float, line_slope: float):
            key = SYMBOL_NAME_MAP.get(sym, sym)
            if key not in self.bank and key.lower() not in self.bank and key.upper() not in self.bank and key not in NATIVE_HANDLED:
                self.current_fallbacks.append(key)
            return inner(sym, gx, g_base_y, fs, adv, ymax, ymin, line_slope)

        return _wrapped


def scale_and_center_strokes(strokes: list[dict[str, Any]], bb, target_rect: fitz.Rect):
    """Scale strokes uniformly to fill target_rect cleanly (full-bleed, capped max zoom so small eqs don't explode)."""
    bx0, by0, bx1, by1 = bb
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    sf = min(target_rect.width / bw, target_rect.height / bh, 1.55)
    new_w, new_h = bw * sf, bh * sf
    dst_x0 = target_rect.x0 + 0.5 * (target_rect.width - new_w)
    dst_y0 = target_rect.y0 + 0.5 * (target_rect.height - new_h)

    out = []
    for st in strokes:
        w = float(st.get("width", 0.56)) * min(1.25, max(0.75, sf))
        if "raw_bezier" in st:
            ox, oy, cmds = st["raw_bezier"]
            nox = dst_x0 + (ox - bx0) * sf
            noy = dst_y0 + (oy - by0) * sf
            ncmds = [
                ("M", c[1] * sf, c[2] * sf, c[3])
                if c[0] == "M"
                else ("C", c[1] * sf, c[2] * sf, c[3] * sf, c[4] * sf, c[5] * sf, c[6] * sf, c[7])
                if c[0] == "C"
                else ("L", c[1] * sf, c[2] * sf, c[3])
                for c in cmds
            ]
            out.append({**st, "width": w, "raw_bezier": (nox, noy, ncmds)})
        else:
            out.append(
                {
                    **st,
                    "width": w,
                    "pts": [(dst_x0 + (x - bx0) * sf, dst_y0 + (y - by0) * sf, pw) for x, y, pw in st["pts"]],
                }
            )
    return out, sf


def sample_stroke_for_ribbon(st: dict[str, Any]) -> list[tuple]:
    """Sample a stroke (raw_bezier or pts) into dense (x, y, half_width) points reflecting true Apple Pencil pressure!"""
    base_w = max(0.32, float(st.get("width", 0.56)) * 0.85)
    pts = []
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        cx, cy, cw = ox, oy, 1.0
        for c in cmds:
            op = c[0]
            if op == "M":
                cx, cy = ox + c[1], oy + c[2]
                cw = max(0.35, min(2.2, float(c[3]) if len(c) > 3 else 1.0))
                pts.append((cx, cy, base_w * cw))
            elif op == "C":
                x1, y1 = ox + c[1], oy + c[2]
                x2, y2 = ox + c[3], oy + c[4]
                x3, y3 = ox + c[5], oy + c[6]
                w3 = max(0.35, min(2.2, float(c[7]) if len(c) > 7 else 1.0))
                for k in range(1, 5):
                    t = k / 4.0
                    u = 1.0 - t
                    px = u * u * u * cx + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3
                    py = u * u * u * cy + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3
                    pw = cw + (w3 - cw) * t
                    pts.append((px, py, base_w * pw))
                cx, cy, cw = x3, y3, w3
            elif op == "L":
                x1, y1 = ox + c[1], oy + c[2]
                w1 = max(0.35, min(2.2, float(c[3]) if len(c) > 3 else 1.0))
                pts.append((x1, y1, base_w * w1))
                cx, cy, cw = x1, y1, w1
    elif "pts" in st:
        for p in st["pts"]:
            pw = max(0.35, min(2.2, float(p[2]) if len(p) > 2 else 1.0))
            pts.append((float(p[0]), float(p[1]), base_w * pw))
    return pts


def draw_strokes_vector_pdf(page: fitz.Page, strokes: list[dict[str, Any]], ink_color=(0.05, 0.07, 0.13)):
    """Render every stroke as a true variable-width filled polygon ribbon reflecting Apple Pencil pressure!"""
    shape = page.new_shape()
    for st in strokes:
        pts = sample_stroke_for_ribbon(st)
        if not pts:
            continue
        if len(pts) == 1:
            x, y, r = pts[0]
            shape.draw_circle(fitz.Point(x, y), max(0.45, r))
            shape.finish(color=None, fill=ink_color)
            continue
        # Deduplicate zero-length consecutive points
        clean = [pts[0]]
        for p in pts[1:]:
            if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 0.08:
                clean.append(p)
        if len(clean) < 2:
            x, y, r = clean[0]
            shape.draw_circle(fitz.Point(x, y), max(0.45, r))
            shape.finish(color=None, fill=ink_color)
            continue

        left_side = []
        right_side = []
        n = len(clean)
        for i, (x, y, r) in enumerate(clean):
            if i == 0:
                dx, dy = clean[1][0] - x, clean[1][1] - y
            elif i == n - 1:
                dx, dy = x - clean[n - 2][0], y - clean[n - 2][1]
            else:
                dx, dy = clean[i + 1][0] - clean[i - 1][0], clean[i + 1][1] - clean[i - 1][1]
            L = max(1e-5, math.hypot(dx, dy))
            nx, ny = -dy / L, dx / L
            left_side.append(fitz.Point(x + nx * r, y + ny * r))
            right_side.append(fitz.Point(x - nx * r, y - ny * r))

        poly = left_side + list(reversed(right_side))
        shape.draw_polyline(poly)
        shape.finish(color=None, fill=ink_color, closePath=True)
        # Soft rounded start/end caps
        shape.draw_circle(fitz.Point(clean[0][0], clean[0][1]), clean[0][2])
        shape.finish(color=None, fill=ink_color)
        shape.draw_circle(fitz.Point(clean[-1][0], clean[-1][1]), clean[-1][2])
        shape.finish(color=None, fill=ink_color)
    shape.commit()
