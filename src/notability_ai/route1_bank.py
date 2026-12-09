"""
route1_bank.py — Route 1 Backend: Lossless Native Cubic Bezier Personal Glyph & Word Bank.

Key guarantees for pixel-exact fidelity inside Notability:
  - ZERO resampling, ZERO synthetic white noise.
  - Exact affine transform applied directly to original Apple Pencil cubic Bezier control points
    (p0, c1, c2, p3) and native per-point pressure w.
  - Size-matched variant selection: picks the variant whose natural height is closest to target_h
    so scale ≈ 1.0 (preserving authentic Apple Pencil pressure taper ratios!).
"""
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ASCENDERS = set("bdfhklt0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZΩΣΦΨΓΛΔ∀∃")
DESCENDERS = set("gjpqyρψηζχξμ")
TALL_OPS = set("∫∑")
BRACKETS = set("()[]{}|")
MATH_OPS = set("=+-<>≤≥≠±→⇒·*×≈≡∝∈∉⊂∪∩⊥∥~")
PUNCT_LOW = set(".,")
PUNCT_HIGH = set("'°")

SYMBOL_NAME_MAP = {
    "minus": "-", "plus": "+", "equal": "=", "comma": ",", "period": ".", "colon": ":",
    "parenleft": "(", "parenright": ")", "bracketleft": "[", "bracketright": "]",
    "braceleft": "{", "braceright": "}", "prime": "'", "int": "∫", "infty": "∞",
    "sum": "∑", "Rightarrow": "⇒", "rightarrow": "→", "cdot": "·", "bar": "|",
    "less": "<", "greater": ">", "leq": "≤", "geq": "≥", "neq": "≠", "pm": "±",
    "uni2112": "L", "uniE238": "L", "\ue238": "L", "uni2212": "-", "uni222B": "∫",
    "uni221E": "∞", "uni2211": "∑", "uni21D2": "⇒", "uni2192": "→", "uni2032": "'",
    "uni00B7": "·", "uni2264": "≤", "uni2265": "≥", "uni2260": "≠", "uni00B1": "±",
    "′": "'", "−": "-", "∗": "*", "ℒ": "L",
    # Extended STEM Unicode mappings (reuse real personal strokes!)
    "⋅": "·", "⟨": "<", "⟩": ">", "ϵ": "ε", "ϕ": "φ", "ϑ": "θ", "ϖ": "π", "ϱ": "ρ", "∼": "~",
}

COMPOUND_STEM_GLYPHS = {"‖", "∬", "∮", "ħ", "\u20d7"}  # norm, double-int, contour-int, hbar, combining vec arrow


def transform_raw_bezier_stroke(
    st: Dict[str, Any],
    src_mx: float,
    src_my: float,
    dst_mx: float,
    dst_my: float,
    sc: float,
    rot: float,
    base_width: float = 0.5977,
    page_idx: int = 0,
) -> Tuple[Optional[Dict[str, Any]], Tuple[float, float, float, float]]:
    """Exact mathematically lossless affine transform on native Notability cubic Bezier segments."""
    cr, sr = math.cos(rot), math.sin(rot)
    ox, oy = float(st["ox"]), float(st["oy"])

    def xform(x_abs: float, y_abs: float):
        dx = (x_abs - src_mx) * sc
        dy = (y_abs - src_my) * sc
        return dst_mx + dx * cr - dy * sr, dst_my + dx * sr + dy * cr

    abs_cmds = []
    xs, ys = [], []
    for seg in st["segs"]:
        cmd = seg[0]
        if cmd == "M":
            x, y = xform(ox + seg[1], oy + seg[2])
            w = float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.2
            abs_cmds.append(("M", x, y, w))
            xs.append(x); ys.append(y)
        elif cmd == "C":
            c1x, c1y = xform(ox + seg[1], oy + seg[2])
            c2x, c2y = xform(ox + seg[3], oy + seg[4])
            x, y = xform(ox + seg[5], oy + seg[6])
            w = float(seg[7]) if 0.2 < float(seg[7]) < 5.0 else 1.2
            abs_cmds.append(("C", c1x, c1y, c2x, c2y, x, y, w))
            xs.extend([c1x, c2x, x]); ys.extend([c1y, c2y, y])
        elif cmd == "L":
            x, y = xform(ox + seg[1], oy + seg[2])
            w = float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.2
            px, py = (abs_cmds[-1][-3], abs_cmds[-1][-2]) if abs_cmds else (x, y)
            abs_cmds.append(("C", px + (x - px) / 3.0, py + (y - py) / 3.0, px + 2 * (x - px) / 3.0, py + 2 * (y - py) / 3.0, x, y, w))
            xs.append(x); ys.append(y)

    if not abs_cmds:
        return None, (0.0, 0.0, 0.0, 0.0)
    new_ox, new_oy = abs_cmds[0][1], abs_cmds[0][2]
    rel_cmds = [
        ("M", c[1] - new_ox, c[2] - new_oy, c[3]) if c[0] == "M"
        else ("C", c[1] - new_ox, c[2] - new_oy, c[3] - new_ox, c[4] - new_oy, c[5] - new_ox, c[6] - new_oy, c[7])
        for c in abs_cmds
    ]
    return {
        "page": page_idx,
        "raw_bezier": (new_ox, new_oy, rel_cmds),
        "width": base_width,
        "dur_ms": int(st.get("dur_ms", 160)),
    }, (min(xs), min(ys), max(xs), max(ys))


class LosslessPersonalBank:
    """Multi-variant lossless Bezier glyph/word bank with size-matched sampling."""

    def __init__(self, labeled_bank_path: Optional[str] = None, seed: int = 20261208):
        self.rng = random.Random(seed)
        self.bank: Dict[str, List[Dict[str, Any]]] = {}
        self._last_id: Dict[str, str] = {}
        self.median_x_height: float = 11.0
        if labeled_bank_path and Path(labeled_bank_path).exists():
            self.load(labeled_bank_path)

    def load(self, path: str):
        p = Path(path)
        if p.suffix == ".json":
            # Curated Penmark-style Virtual Handwriting Card (`personal_card.json`)
            obj = json.loads(p.read_text(encoding="utf-8"))
            self.median_x_height = float(obj.get("median_x_height", 11.0))
            for sym, variants in obj.get("symbols", {}).items():
                if variants:
                    self.bank[sym] = list(variants)
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                lbl = rec.get("label")
                if lbl and self._plausible_shape(lbl, rec):
                    self.bank.setdefault(lbl, []).append(rec)

    @staticmethod
    def _plausible_shape(lbl: str, rec: Dict[str, Any]) -> bool:
        """Reject VLM label noise using cheap geometric priors (aspect ratio)."""
        w = max(0.5, float(rec.get("w", 1.0)))
        h = max(0.5, float(rec.get("h", 1.0)))
        if lbl in ("-", "\u2212"):
            return w >= 2.2 * h
        if lbl == "=":
            return w >= 1.3 * h and len(rec.get("strokes", [])) <= 2 or w >= 1.6 * h
        if lbl in ("(", ")", "[", "]", "|", "{", "}"):
            return h >= 1.7 * w
        if lbl in ("\u222b",):
            return h >= 1.8 * w
        if lbl in (".", ",", "\u00b7"):
            return max(w, h) <= 8.0
        return True

    def pick_size_matched(self, key: str, target_h: float) -> Optional[Dict[str, Any]]:
        variants = self.bank.get(key)
        if not variants:
            return None
        if len(variants) == 1:
            return variants[0]
        prev = self._last_id.get(key)
        pool = [v for v in variants if v.get("id") != prev] or variants
        # Prefer top-K variants closest to target_h so scale stays near 1.0!
        pool_sorted = sorted(pool, key=lambda v: abs(float(v.get("h", target_h)) - target_h))
        top_k = pool_sorted[: min(6, len(pool_sorted))]
        chosen = self.rng.choice(top_k)
        self._last_id[key] = chosen.get("id", "")
        return chosen

    def make_glyph_placer(
        self,
        base_width: float = 0.56,
        scale_clamp: Tuple[float, float] = (0.14, 1.45),
        page_idx: int = 0,
    ):
        """
        Penmark-grade typographic glyph placer:
        Uses calibrated x-height / cap-height / descender / math-axis anchors and
        non-repeating curated lossless Apple Pencil cubic-Bezier variants.
        """
        def _placer(sym: str, gx: float, g_base_y: float, fs: float, adv: float, ymax: float, ymin: float, line_slope: float):
            key = SYMBOL_NAME_MAP.get(sym, sym)
            stroke_w = base_width * min(1.0, max(0.74, fs / 14.5))

            # Compound STEM symbols built directly from the user's OWN lossless strokes!
            if key == "‖" and "|" in self.bank:
                s1, b1 = _placer("|", gx - 1.2, g_base_y, fs, adv * 0.55, ymax, ymin, line_slope)
                s2, b2 = _placer("|", gx + 2.2, g_base_y, fs, adv * 0.55, ymax, ymin, line_slope)
                return s1 + s2, (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
            if key == "∬" and "∫" in self.bank:
                s1, b1 = _placer("∫", gx - 2.0, g_base_y, fs, adv * 0.55, ymax, ymin, line_slope)
                s2, b2 = _placer("∫", gx + 4.5, g_base_y, fs, adv * 0.55, ymax, ymin, line_slope)
                return s1 + s2, (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
            if key == "∮" and "∫" in self.bank:
                s1, b1 = _placer("∫", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                cx, cy = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
                rad = max(3.2, fs * 0.24)
                ring = [(cx + rad * math.cos(2 * math.pi * k / 12), cy + rad * math.sin(2 * math.pi * k / 12), 0.95) for k in range(13)]
                s1.append({"page": page_idx, "pts": ring, "width": stroke_w * 0.9})
                return s1, (min(b1[0], cx - rad), b1[1], max(b1[2], cx + rad), b1[3])
            if key == "ħ" and "h" in self.bank:
                s1, b1 = _placer("h", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                bar_y = b1[1] + 0.28 * (b1[3] - b1[1])
                bar = [(b1[0] - 1.0, bar_y + 1.0, 0.9), (b1[0] + 0.65 * (b1[2] - b1[0]), bar_y - 1.0, 1.0)]
                s1.append({"page": page_idx, "pts": bar, "width": stroke_w * 0.9})
                return s1, (min(b1[0], b1[0] - 1.0), b1[1], b1[2], b1[3])
            if key == "\u20d7":  # \vec{x} combining right arrow placed cleanly above host letter
                ay = g_base_y - 0.88 * fs
                x0, x1 = gx - 1.5, gx + max(6.5, fs * 0.52)
                shaft = [(x0, ay, 0.85), (0.5 * (x0 + x1), ay - 0.3, 0.95), (x1, ay, 0.90)]
                head = [(x1 - 2.2, ay - 1.7, 0.85), (x1, ay, 1.0), (x1 - 2.2, ay + 1.6, 0.85)]
                return [
                    {"page": page_idx, "pts": shaft, "width": stroke_w * 0.85},
                    {"page": page_idx, "pts": head, "width": stroke_w * 0.85},
                ], (x0, ay - 2.0, x1, ay + 2.0)

            if key == "∏":  # \prod (3 crisp strokes matching user's pen width!)
                x0, x1 = gx + 1.5, gx + max(9.5, fs * 0.72)
                yt, yb = g_base_y - 0.85 * fs, g_base_y + 0.10 * fs
                top = [(x0 - 1.0, yt, 0.95), (0.5 * (x0 + x1), yt, 1.05), (x1 + 1.0, yt, 0.95)]
                l_leg = [(x0 + 1.5, yt, 1.0), (x0 + 1.5, yb, 1.05)]
                r_leg = [(x1 - 1.5, yt, 1.0), (x1 - 1.5, yb, 1.05)]
                return [
                    {"page": page_idx, "pts": top, "width": stroke_w},
                    {"page": page_idx, "pts": l_leg, "width": stroke_w},
                    {"page": page_idx, "pts": r_leg, "width": stroke_w},
                ], (x0 - 1.0, yt - 1.0, x1 + 1.0, yb + 1.0)
            if key == "†":  # \dagger
                cx = gx + 0.45 * adv
                yt, yb = g_base_y - 0.80 * fs, g_base_y + 0.05 * fs
                ym = yt + 0.32 * (yb - yt)
                w = max(4.5, fs * 0.34)
                return [
                    {"page": page_idx, "pts": [(cx, yt, 0.95), (cx, yb, 1.05)], "width": stroke_w * 0.9},
                    {"page": page_idx, "pts": [(cx - w * 0.5, ym, 0.9), (cx + w * 0.5, ym, 0.95)], "width": stroke_w * 0.9},
                ], (cx - w * 0.5, yt, cx + w * 0.5, yb)
            if key == "∧":  # \wedge
                cx = gx + 0.5 * adv
                yt, yb = g_base_y - 0.58 * fs, g_base_y - 0.08 * fs
                w = max(5.5, fs * 0.42)
                return [
                    {"page": page_idx, "pts": [(cx - w * 0.5, yb, 0.95), (cx, yt, 1.05)], "width": stroke_w},
                    {"page": page_idx, "pts": [(cx, yt, 1.05), (cx + w * 0.5, yb, 0.95)], "width": stroke_w},
                ], (cx - w * 0.5, yt, cx + w * 0.5, yb)
            if key == "⌣":  # \smile (cup product)
                cx = gx + 0.5 * adv
                yt, yb = g_base_y - 0.48 * fs, g_base_y - 0.14 * fs
                w = max(6.0, fs * 0.48)
                pts = [(cx - w * 0.5, yt, 0.9), (cx - w * 0.25, yb, 1.05), (cx, yb + 0.6, 1.1), (cx + w * 0.25, yb, 1.05), (cx + w * 0.5, yt, 0.9)]
                return [{"page": page_idx, "pts": pts, "width": stroke_w}], (cx - w * 0.5, yt, cx + w * 0.5, yb + 1.0)
            if key in ("…", "⋯"):  # \dots / \cdots
                ym = g_base_y - (0.34 * fs if key == "⋯" else 0.08 * fs)
                x0 = gx + 1.0
                d = max(3.5, fs * 0.28)
                sts = [
                    {"page": page_idx, "pts": [(x0 + k * d - 0.4, ym, 1.1), (x0 + k * d + 0.4, ym + 0.3, 1.1)], "width": stroke_w}
                    for k in range(3)
                ]
                return sts, (x0 - 0.6, ym - 1.0, x0 + 2 * d + 0.6, ym + 1.0)
            if key == "⋱":  # \ddots
                x0, y0 = gx + 1.0, g_base_y - 0.68 * fs
                dx, dy = max(3.5, fs * 0.28), max(2.8, fs * 0.24)
                sts = [
                    {"page": page_idx, "pts": [(x0 + k * dx - 0.4, y0 + k * dy, 1.1), (x0 + k * dx + 0.4, y0 + k * dy + 0.3, 1.1)], "width": stroke_w}
                    for k in range(3)
                ]
                return sts, (x0 - 0.6, y0 - 1.0, x0 + 2 * dx + 0.6, y0 + 2 * dy + 1.0)
            if key == "\ue0f0":  # Feynman slash \not{\partial}
                s1, b1 = _placer("∂", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                sl = [
                    (b1[0] - 1.2, b1[3] + 1.2, 0.85),
                    (0.5 * (b1[0] + b1[2]) + self.rng.uniform(-0.4, 0.4), 0.5 * (b1[1] + b1[3]) + self.rng.uniform(-0.4, 0.4), 1.02),
                    (b1[2] + 1.4, b1[1] - 1.2, 0.88),
                ]
                s1.append({"page": page_idx, "pts": sl, "width": stroke_w * 0.92})
                return s1, (b1[0] - 1.2, b1[1] - 1.2, b1[2] + 1.4, b1[3] + 1.2)
            if key == ";":  # semicolon: dot above comma (using user's real comma if available!)
                s_c, b_c = _placer(",", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                cx = 0.5 * (b_c[0] + b_c[2]) + self.rng.uniform(-0.3, 0.3)
                dy_dot = g_base_y - 0.36 * fs
                dot_st = {"page": page_idx, "pts": [(cx - 0.5, dy_dot, 1.1), (cx + 0.5, dy_dot + 0.4, 1.15), (cx, dy_dot - 0.3, 0.9)], "width": stroke_w}
                return [dot_st] + s_c, (min(b_c[0], cx - 0.8), min(b_c[1], dy_dot - 0.8), max(b_c[2], cx + 0.8), b_c[3])
            if key in ("¯", "˙", "¨", "^", "~"):  # combining bar / dot / ddot / hat / tilde
                cx, ay = gx + 0.45 * adv, g_base_y - 0.85 * fs
                w = max(5.8, fs * 0.46)
                if key == "¯":
                    t_j = self.rng.uniform(-0.5, 0.5)
                    pts = [(cx - w * 0.5, ay + t_j, 0.88), (cx, ay - 0.3, 1.0), (cx + w * 0.5, ay - t_j, 0.88)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w * 0.88}], (cx - w * 0.5, ay - 1.5, cx + w * 0.5, ay + 1.5)
                if key == "˙":
                    pts = [(cx - 0.5, ay, 1.15), (cx + 0.5, ay + 0.4, 1.15)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w * 0.9}], (cx - 1.0, ay - 1.0, cx + 1.0, ay + 1.0)
                if key == "¨":
                    d1 = [(cx - 2.0, ay, 1.12), (cx - 1.3, ay + 0.3, 1.12)]
                    d2 = [(cx + 1.3, ay, 1.12), (cx + 2.0, ay + 0.3, 1.12)]
                    return [
                        {"page": page_idx, "pts": d1, "width": stroke_w * 0.9},
                        {"page": page_idx, "pts": d2, "width": stroke_w * 0.9},
                    ], (cx - 2.4, ay - 1.0, cx + 2.4, ay + 1.0)
                if key == "^":
                    # Two crisp hand-drawn strokes meeting at a sharp caret peak so Schneider Bezier never flattens it!
                    s_l = [(cx - w * 0.46, ay + 2.2, 0.85), (cx - w * 0.22, ay + 0.5, 0.98), (cx, ay - 1.4, 1.08)]
                    s_r = [(cx, ay - 1.4, 1.08), (cx + w * 0.22, ay + 0.5, 0.98), (cx + w * 0.46, ay + 2.2, 0.85)]
                    return [
                        {"page": page_idx, "pts": s_l, "width": stroke_w * 0.9},
                        {"page": page_idx, "pts": s_r, "width": stroke_w * 0.9},
                    ], (cx - w * 0.48, ay - 1.6, cx + w * 0.48, ay + 2.4)
                pts = [(cx - w * 0.5, ay + 1.0, 0.88), (cx - w * 0.17, ay - 1.1, 1.02), (cx + w * 0.17, ay + 1.1, 1.02), (cx + w * 0.5, ay - 1.0, 0.88)]
                return [{"page": page_idx, "pts": pts, "width": stroke_w * 0.88}], (cx - w * 0.5, ay - 1.5, cx + w * 0.5, ay + 2.2)

            if key not in self.bank:
                if key.lower() in self.bank:
                    key = key.lower()
                elif key.upper() in self.bank:
                    key = key.upper()

            # Target visual height calibrated to font size `fs` (x-height ≈ 0.56 * fs, cap ≈ 0.84 * fs)
            if key in TALL_OPS:
                target_h = fs * 1.55
            elif key in BRACKETS:
                target_h = fs * 1.12
            elif key in ASCENDERS:
                target_h = fs * 0.84
            elif key in DESCENDERS:
                target_h = fs * 0.88
            elif key in ("=", "≤", "≥", "≠", "±", "+", "→", "⇒"):
                target_h = fs * 0.46
            elif key in ("-",):
                target_h = fs * 0.14
            elif key in PUNCT_LOW or key in PUNCT_HIGH:
                target_h = fs * 0.24
            else:
                target_h = fs * 0.58

            chosen = self.pick_size_matched(key, target_h)
            if chosen is None and key == "}" and "{" in self.bank:
                # Mirror `{` horizontally to synthesize an exact-style `}`!
                src = self.pick_size_matched("{", target_h)
                if src is not None:
                    x0, y0, x1, y1 = src["bb"]
                    mx = 0.5 * (x0 + x1)
                    mir_strokes = []
                    for st in src["strokes"]:
                        sox, soy = float(st["ox"]), float(st["oy"])
                        new_ox = 2.0 * mx - sox
                        new_segs = []
                        for seg in st["segs"]:
                            if seg[0] == "M":
                                new_segs.append(["M", -seg[1], seg[2], seg[3]])
                            elif seg[0] == "C":
                                new_segs.append(["C", -seg[1], seg[2], -seg[3], seg[4], -seg[5], seg[6], seg[7]])
                            elif seg[0] == "L":
                                new_segs.append(["L", -seg[1], seg[2], seg[3]])
                        mir_strokes.append({**st, "ox": new_ox, "oy": soy, "segs": new_segs})
                    chosen = {**src, "strokes": mir_strokes}

            if chosen is None:
                # Clean native Apple-Pencil micro-strokes for tiny punctuation (',', '.', "'", '·')
                stroke_w = base_width * min(1.0, max(0.76, fs / 14.5))
                if key == "'":
                    px = gx + 0.35 * adv
                    py = g_base_y - 0.78 * fs
                    pts = [(px + 0.8, py, 1.05), (px + 0.1, py + 2.4, 1.15), (px - 0.8, py + 4.8, 0.75)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w}], (px - 1.0, py, px + 1.0, py + 5.0)
                if key == ",":
                    px = gx + 0.40 * adv
                    py = g_base_y - 1.2
                    pts = [(px + 0.5, py, 1.10), (px + 0.1, py + 2.2, 1.15), (px - 1.1, py + 4.4, 0.70)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w}], (px - 1.2, py, px + 0.8, py + 4.6)
                if key in (".", "·"):
                    px = gx + 0.45 * adv
                    py = g_base_y - (0.35 * fs if key == "·" else 1.5)
                    pts = [(px - 0.6, py, 1.15), (px + 0.6, py + 0.5, 1.20), (px, py - 0.4, 0.90)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w}], (px - 1.0, py - 1.0, px + 1.0, py + 1.0)
                if key == "ρ":
                    cx, cy = gx + 0.5 * adv, g_base_y - 0.30 * fs
                    r = fs * 0.24
                    pts = [(cx - r, g_base_y + 0.28 * fs, 0.90), (cx - r * 0.7, cy, 1.10)] + [
                        (cx + r * math.cos(a), cy + r * math.sin(a), 1.05) for a in (3.14, 4.2, 5.3, 6.28, 1.1, 2.2, 3.0)
                    ]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w}], (cx - r - 1, cy - r - 1, cx + r + 1, g_base_y + 0.28 * fs)
                if key == "η":
                    x0, yb, yt = gx + 1.5, g_base_y, g_base_y - 0.52 * fs
                    w = max(5.5, fs * 0.44)
                    pts = [
                        (x0, yt + 1.0, 0.95), (x0 + 0.5, yb, 1.10),
                        (x0 + 0.8, yt + 1.5, 0.95), (x0 + w * 0.55, yt, 1.05),
                        (x0 + w, yt + 1.5, 1.05), (x0 + w * 0.85, yb + 0.30 * fs, 0.85),
                    ]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w}], (x0 - 1, yt - 1, x0 + w + 1, yb + 0.30 * fs)
                if key == "ψ":
                    cx, yb, yt = gx + 0.5 * adv, g_base_y, g_base_y - 0.62 * fs
                    w = max(6.0, fs * 0.46)
                    cup = [(cx - w * 0.5, yt + 1.5, 0.95), (cx - w * 0.35, yb - 0.5, 1.10), (cx, yb, 1.12), (cx + w * 0.35, yb - 0.5, 1.05), (cx + w * 0.5, yt + 1.5, 0.90)]
                    stem = [(cx, yt - 1.5, 0.95), (cx - 0.3, yb + 0.28 * fs, 1.05)]
                    return [
                        {"page": page_idx, "pts": cup, "width": stroke_w},
                        {"page": page_idx, "pts": stem, "width": stroke_w},
                    ], (cx - w * 0.5 - 1, yt - 1.5, cx + w * 0.5 + 1, yb + 0.28 * fs)
                x0 = gx + 1.0
                x1 = gx + max(3.5, adv * 0.65)
                ym = g_base_y - fs * 0.35
                pts = [(x0, ym, 0.85), (0.5 * (x0 + x1), ym, 1.05), (x1, ym, 0.80)]
                return [{"page": page_idx, "pts": pts, "width": stroke_w}], (x0, ym - 2.0, x1, ym + 2.0)

            x0, y0, x1, y1 = chosen["bb"]
            src_w = max(1.5, float(x1 - x0))
            src_h = max(1.5, float(y1 - y0))
            src_mx = 0.5 * (x0 + x1)

            if "y_baseline" in chosen and "x_height_guide" in chosen:
                # Hand-filled 10x template: uniform x-height scale across ALL 120 symbols,
                # PLUS exact typographic axis anchoring so baseline & math-axis align to < 0.3pt!
                xh_guide = max(4.0, float(chosen["x_height_guide"]))
                sc = min(max((fs * 0.58 * self.rng.uniform(0.97, 1.03)) / xh_guide, scale_clamp[0]), scale_clamp[1])
                dst_mx = gx + 0.48 * adv
                if key in MATH_OPS or key in BRACKETS or key in TALL_OPS:
                    # Center operators (=, +, -, =>, <=, >=) & delimiters ((), [], {}, |, ∫, ∑) on EXACT math axis!
                    src_my = 0.5 * (y0 + y1)
                    dst_my = g_base_y - 0.34 * fs
                elif key in PUNCT_HIGH:
                    src_my = 0.5 * (y0 + y1)
                    dst_my = g_base_y - 0.72 * fs
                elif key in PUNCT_LOW:
                    src_my = y1
                    dst_my = g_base_y + (0.12 * fs if key == "," else 0.0)
                elif key in DESCENDERS or any(c in DESCENDERS for c in key):
                    # Descenders (g, j, p, q, y, dy, exp, log) use the exact 4-line guide baseline!
                    src_my = float(chosen["y_baseline"])
                    dst_my = g_base_y + self.rng.uniform(-0.25, 0.25)
                else:
                    # Non-descender letters, digits, ligatures (a-z, A-Z, 0-9, det, sin, cos, lim, ln, dx, dt):
                    # Pin true ink bottom directly onto the baseline so `det(A) = 11` aligns 100% flat!
                    src_my = y1
                    dst_my = g_base_y + self.rng.uniform(-0.25, 0.25)
            else:
                src_my = 0.5 * (y0 + y1)
                # Width-driven scaling for horizontal operators (-, =, +, ->, =>) so minus isn't blown up!
                if key in ("-", "=", "+", "→", "⇒"):
                    target_w = fs * (0.56 if key in ("-", "=", "+") else 0.85)
                    sc = min(max(target_w / src_w, scale_clamp[0]), scale_clamp[1])
                elif key in PUNCT_LOW or key in PUNCT_HIGH:
                    sc = min(max(target_h / max(src_w, src_h), 0.45), 1.15)
                else:
                    sc = min(max((target_h * self.rng.uniform(0.96, 1.04)) / src_h, scale_clamp[0]), scale_clamp[1])

                out_h = src_h * sc
                dst_mx = gx + 0.48 * adv
                if key in DESCENDERS:
                    dst_my = g_base_y - 0.18 * out_h
                elif key in TALL_OPS or key in BRACKETS or key in MATH_OPS:
                    dst_my = g_base_y - 0.34 * fs
                elif key in PUNCT_LOW:
                    dst_my = g_base_y - 0.08 * fs
                elif key in PUNCT_HIGH:
                    dst_my = g_base_y - 0.72 * fs
                else:
                    dst_my = g_base_y - 0.50 * out_h + self.rng.uniform(-0.35, 0.35)

            rot = line_slope + self.rng.uniform(-0.032, 0.032)
            # Subtle stroke width scaling for sub/superscripts so small indices stay crisp!
            stroke_w = base_width * min(1.0, max(0.76, fs / 14.5))
            out_sts = []
            minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
            for st in chosen["strokes"]:
                nst, sbb = transform_raw_bezier_stroke(
                    st, src_mx, src_my, dst_mx, dst_my, sc, rot,
                    base_width=stroke_w, page_idx=page_idx,
                )
                if nst is not None:
                    out_sts.append(nst)
                    minx = min(minx, sbb[0]); miny = min(miny, sbb[1])
                    maxx = max(maxx, sbb[2]); maxy = max(maxy, sbb[3])
            if not out_sts:
                return [], (gx, g_base_y - fs, gx + adv, g_base_y)
            return out_sts, (minx, miny, maxx, maxy)

        return _placer
