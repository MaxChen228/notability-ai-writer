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


ASCENDERS = set("bdfhlt0123456789SYLIM")
DESCENDERS = set("gyp")
TALL_OPS = set("∫")
BRACKETS = set("()[]{}|")

SYMBOL_NAME_MAP = {
    "minus": "-", "plus": "+", "equal": "=", "comma": ",", "period": ".", "colon": ":",
    "parenleft": "(", "parenright": ")", "bracketleft": "[", "bracketright": "]",
    "braceleft": "{", "braceright": "}", "prime": "'", "int": "∫", "infty": "∞",
    "sum": "∑", "Rightarrow": "⇒", "cdot": "·", "bar": "|",
    "uni2112": "L", "uniE238": "L", "\ue238": "L", "uni2212": "-", "uni222B": "∫",
    "uni221E": "∞", "uni2211": "∑", "uni21D2": "⇒", "uni2032": "'", "uni00B7": "·",
    "′": "'", "−": "-",
}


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

    def __init__(self, labeled_bank_jsonl: Optional[str] = None, seed: int = 20261208):
        self.rng = random.Random(seed)
        self.bank: Dict[str, List[Dict[str, Any]]] = {}
        self._last_id: Dict[str, str] = {}
        if labeled_bank_jsonl and Path(labeled_bank_jsonl).exists():
            self.load(labeled_bank_jsonl)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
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
        base_width: float = 0.5977,
        scale_clamp: Tuple[float, float] = (0.55, 1.55),
        page_idx: int = 0,
    ):
        """
        Returns a `glyph_placer(sym, gx, g_base_y, fs, adv, ymax, ymin, line_slope)`
        compatible with `pdf_layout.layout_latex_line_with_backend`.
        """
        def _placer(sym: str, gx: float, g_base_y: float, fs: float, adv: float, ymax: float, ymin: float, line_slope: float):
            key = SYMBOL_NAME_MAP.get(sym, sym)
            if key not in self.bank:
                # Case-insensitive fallback for rare uppercase/lowercase letters
                if key.lower() in self.bank:
                    key = key.lower()
                elif key.upper() in self.bank:
                    key = key.upper()

            if key in TALL_OPS:
                target_h = fs * 1.48
            elif key in BRACKETS:
                target_h = fs * 1.10
            elif key in ASCENDERS or key.isupper():
                target_h = fs * 0.85
            elif key in DESCENDERS:
                target_h = fs * 0.90
            elif key in ("-", "=", "+"):
                target_h = fs * 0.42
            else:
                target_h = fs * 0.62

            chosen = self.pick_size_matched(key, target_h)
            if chosen is None:
                # Clean fallback stroke if symbol is missing from bank
                x0 = gx + 1.0
                x1 = gx + max(3.5, adv * 0.65)
                ym = g_base_y - fs * 0.35
                pts = [(x0, ym, 0.85), (0.5 * (x0 + x1), ym, 1.05), (x1, ym, 0.80)]
                return [{"page": page_idx, "pts": pts, "width": base_width}], (x0, ym - 2.0, x1, ym + 2.0)

            x0, y0, x1, y1 = chosen["bb"]
            src_w = max(2.0, float(x1 - x0))
            src_h = max(2.0, float(y1 - y0))
            src_mx = 0.5 * (x0 + x1)
            src_my = 0.5 * (y0 + y1)

            if key in ("-", "=", "+", ",", "."):
                sc = min(max(fs * 0.52 / src_w, scale_clamp[0]), scale_clamp[1])
            else:
                sc = min(max(target_h / src_h, scale_clamp[0]), scale_clamp[1])

            dst_mx = gx + 0.48 * adv
            if key in DESCENDERS:
                dst_my = g_base_y - 0.30 * (src_h * sc)
            elif key in ("-", "=", "+"):
                dst_my = g_base_y - 0.36 * fs
            elif key in (",", "."):
                dst_my = g_base_y - 0.10 * fs
            else:
                dst_my = g_base_y - 0.50 * (src_h * sc)

            rot = line_slope + self.rng.uniform(-0.045, 0.045)
            out_sts = []
            minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
            for st in chosen["strokes"]:
                nst, sbb = transform_raw_bezier_stroke(
                    st, src_mx, src_my, dst_mx, dst_my, sc, rot,
                    base_width=base_width, page_idx=page_idx,
                )
                if nst is not None:
                    out_sts.append(nst)
                    minx = min(minx, sbb[0]); miny = min(miny, sbb[1])
                    maxx = max(maxx, sbb[2]); maxy = max(maxy, sbb[3])
            if not out_sts:
                return [], (gx, g_base_y - fs, gx + adv, g_base_y)
            return out_sts, (minx, miny, maxx, maxy)

        return _placer
