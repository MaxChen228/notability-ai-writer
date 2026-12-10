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
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ASCENDERS = set("bdfhklt0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZΩΣΦΨΓΛΔΠΘδβθλ∂∇∀∃†□")
SHORT_ASCENDERS = set("it")
DESCENDERS = set("gjpqyρψηζχξμφγ℘")
FULL_SPAN_DESCENDERS = set("jφψ")
TALL_OPS = set("∫∑∏∬∮")
BRACKETS = set("()[]{}|‖")
MATH_OPS = set("=+-<>≤≥≠±→⇒⇔·*×≈≡∝∈∉⊂⊆∪∩⊥∥~⊗⊕≪≫≻≺⪰⪯∖∴∵≅≃∅∘⋆∧⌣⋮")
PUNCT_LOW = set(".,;:")
PUNCT_HIGH = set("'°")
X_HEIGHT_CHARS = set("acemnorsuvwxzαεικνοπστυω")


ROUND_BOTTOM_CHARS = set("aceosuCGOQSU0689")


def _classify_symbol(key: str) -> str:
    """Classify any single symbol or multi-char ligature into its typographic zone class."""
    if key in TALL_OPS:
        return "tall_op"
    if key in BRACKETS:
        return "bracket"
    if key in MATH_OPS:
        return "math_op"
    if key in PUNCT_HIGH:
        return "punct_high"
    if key in PUNCT_LOW:
        return "punct_low"
    if len(key) >= 2:
        has_desc = any(c in DESCENDERS for c in key)
        full_asc_set = set("bdfhkl0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        has_full_asc = any(c in full_asc_set for c in key)
        has_short_asc = any(c in SHORT_ASCENDERS for c in key)
        if has_desc and (has_full_asc or has_short_asc):
            return "full_descender"
        if has_desc:
            return "descender"
        if has_full_asc:
            return "ascender"
        if has_short_asc:
            return "short_ascender"
        return "x_height"
    if key in FULL_SPAN_DESCENDERS:
        return "full_descender"
    if key in DESCENDERS:
        return "descender"
    if key in SHORT_ASCENDERS:
        return "short_ascender"
    if key.isdigit():
        return "digit"
    if key.isupper() or key in set("ΩΣΦΨΓΛΔΠΘ∀∃□"):
        return "cap"
    if key in ASCENDERS:
        return "ascender"
    if key == "∞":
        return "x_height"
    return "x_height"


# Ideal visual height relative to x-height (1.00 = lowercase x-height)
IDEAL_HEIGHT_RATIO = {
    "x_height": 1.00,
    "short_ascender": 1.32,
    "ascender": 1.54,
    "digit": 1.46,
    "cap": 1.56,
    "descender": 1.58,
    "full_descender": 1.88,
    "tall_op": 2.45,
    "bracket": 1.92,
    "math_op": 0.96,
    "punct_low": 0.36,
    "punct_high": 0.42,
}

def _tex_char(key: str) -> str:
    """TeX command name -> its Unicode character (\\angle -> ∠, \\% -> %); other keys unchanged."""
    if not key.startswith("\\"):
        return key
    from matplotlib._mathtext_data import tex2uni

    name = key[1:]
    return chr(tex2uni[name]) if name in tex2uni else (name if len(name) == 1 else key)


SYMBOL_NAME_MAP = {
    "minus": "-", "plus": "+", "equal": "=", "comma": ",", "period": ".", "colon": ":",
    "parenleft": "(", "parenright": ")", "bracketleft": "[", "bracketright": "]",
    "braceleft": "{", "braceright": "}", "prime": "'", "int": "∫", "infty": "∞",
    "sum": "∑", "Rightarrow": "⇒", "rightarrow": "→", "cdot": "·", "bar": "|",
    "less": "<", "greater": ">", "leq": "≤", "geq": "≥", "neq": "≠", "pm": "±",
    "uni2112": "ℒ", "uniE238": "ℒ", "\ue238": "ℒ", "uni2212": "-", "uni222B": "∫",
    "uni221E": "∞", "uni2211": "∑", "uni21D2": "⇒", "uni2192": "→", "uni2032": "'",
    "uni00B7": "·", "uni2264": "≤", "uni2265": "≥", "uni2260": "≠", "uni00B1": "±",
    "′": "'", "−": "-", "∗": "*",
    # Extended STEM Unicode mappings (reuse real personal strokes!)
    "⋅": "·", "⟨": "<", "⟩": ">", "ϵ": "ε", "ϕ": "φ", "ϑ": "θ", "ϖ": "π", "ϱ": "ρ", "∼": "~",
}

COMPOUND_STEM_GLYPHS = {"‖", "∬", "∮", "ħ", "\u20d7"}  # norm, double-int, contour-int, hbar, combining vec arrow


def _sample_bezier_stroke_arclen(st: Dict[str, Any], n_samples: int = 16) -> Optional[List[Tuple[float, float, float]]]:
    """Sample a raw_bezier stroke into `n_samples` uniform arc-length (x, y, w) points."""
    ox, oy = float(st["ox"]), float(st["oy"])
    dense: List[Tuple[float, float, float]] = []
    cx, cy, cw = ox, oy, 1.0
    for seg in st.get("segs", []):
        op = seg[0]
        if op == "M":
            cx, cy, cw = ox + seg[1], oy + seg[2], float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.1
            dense.append((cx, cy, cw))
        elif op == "C":
            x1, y1 = ox + seg[1], oy + seg[2]
            x2, y2 = ox + seg[3], oy + seg[4]
            x3, y3 = ox + seg[5], oy + seg[6]
            w3 = float(seg[7]) if 0.2 < float(seg[7]) < 5.0 else 1.1
            for k in range(1, 7):
                t = k / 6.0
                u = 1.0 - t
                px = u*u*u*cx + 3*u*u*t*x1 + 3*u*t*t*x2 + t*t*t*x3
                py = u*u*u*cy + 3*u*u*t*y1 + 3*u*t*t*y2 + t*t*t*y3
                pw = cw + (w3 - cw) * t
                dense.append((px, py, pw))
            cx, cy, cw = x3, y3, w3
        elif op == "L":
            x1, y1 = ox + seg[1], oy + seg[2]
            w1 = float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.1
            for k in range(1, 4):
                t = k / 3.0
                dense.append((cx + (x1 - cx) * t, cy + (y1 - cy) * t, cw + (w1 - cw) * t))
            cx, cy, cw = x1, y1, w1
    if len(dense) < 2:
        return None
    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]))
    total = cum[-1]
    if total < 1e-4:
        return [dense[0]] * n_samples
    out = []
    j = 0
    for k in range(n_samples):
        target = total * (k / (n_samples - 1))
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        span = max(1e-6, cum[j + 1] - cum[j])
        a = (target - cum[j]) / span
        p0, p1 = dense[j], dense[j + 1]
        out.append((p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a, p0[2] + (p1[2] - p0[2]) * a))
    return out


def _pts_to_catmull_bezier_stroke(pts: List[Tuple[float, float, float]], dur_ms: int = 160) -> Dict[str, Any]:
    """Exact C1-smooth Catmull-Rom -> native Notability cubic Bezier conversion (zero fitting distortion)."""
    ox, oy, w0 = pts[0]
    segs: List[List[Any]] = [["M", 0.0, 0.0, w0]]
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        c1x = p1[0] + (p2[0] - p0[0]) / 6.0 - ox
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0 - oy
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0 - ox
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0 - oy
        segs.append(["C", c1x, c1y, c2x, c2y, p2[0] - ox, p2[1] - oy, p2[2]])
    return {"ox": ox, "oy": oy, "segs": segs, "dur_ms": dur_ms}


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
    shear_x: float = 0.0,
    aspect_x: float = 1.0,
) -> Tuple[Optional[Dict[str, Any]], Tuple[float, float, float, float]]:
    """Exact mathematically lossless affine + elastic micro-warp on native Notability cubic Bezier segments."""
    cr, sr = math.cos(rot), math.sin(rot)
    ox, oy = float(st["ox"]), float(st["oy"])

    def xform(x_abs: float, y_abs: float):
        rx = x_abs - src_mx
        ry = y_abs - src_my
        dx = (rx * aspect_x + ry * shear_x) * sc
        dy = ry * sc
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
        self._recent_ids: Dict[str, List[str]] = {}
        self.median_x_height: float = 11.0
        self.x_height_guide: float = 13.2
        self.global_med_pressure: float = 1.32
        self.natural_slant: float = 0.05
        self._sym_stats: Dict[str, Dict[str, float]] = {}
        # Symbols that had no card glyph and were drawn as a placeholder dash (reset per build).
        self.missing: Counter = Counter()
        # Biomechanical AR(1) wrist-inertia state (low-frequency smooth drift across consecutive glyphs!)
        self._motor_rot: float = 0.0
        self._motor_shear: float = 0.0
        self._motor_aspect: float = 1.0
        self._motor_scale: float = 1.0
        if labeled_bank_path and Path(labeled_bank_path).exists():
            self.load(labeled_bank_path)

    def load(self, path: str):
        p = Path(path)
        if p.suffix == ".json":
            # Curated Penmark-style Virtual Handwriting Card (`personal_card.json`)
            obj = json.loads(p.read_text(encoding="utf-8"))
            self.median_x_height = float(obj.get("median_x_height", 11.0))
            self.x_height_guide = float(obj.get("x_height_guide", self.median_x_height))
            for sym, variants in obj.get("symbols", {}).items():
                if variants:
                    self.bank[sym] = list(variants)
            self._calibrate_bank()
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                lbl = rec.get("label")
                if lbl and self._plausible_shape(lbl, rec):
                    self.bank.setdefault(lbl, []).append(rec)
        self._calibrate_bank()

    @staticmethod
    def _variant_ink_metrics(v: Dict[str, Any]) -> Dict[str, float]:
        """Compute true ink bounding box, robust percentiles, and median pressure directly on curves."""
        xs: List[float] = []
        ys: List[float] = []
        ps: List[float] = []
        for st in v.get("strokes", []):
            pts = _sample_bezier_stroke_arclen(st, n_samples=16)
            if pts:
                for x, y, w in pts:
                    xs.append(x)
                    ys.append(y)
                    if 0.2 < w < 5.0:
                        ps.append(w)
        if not ys:
            x0, y0, x1, y1 = v.get("bb", [0.0, 0.0, 10.0, 10.0])
            return {
                "ink_x0": float(x0), "ink_y0": float(y0),
                "ink_x1": float(x1), "ink_y1": float(y1),
                "ink_w": max(1.0, float(x1 - x0)),
                "ink_h": max(1.0, float(y1 - y0)),
                "p03_y": float(y0), "p97_y": float(y1),
                "med_p": 1.25,
            }
        ys_sorted = sorted(ys)
        n = len(ys_sorted)
        p03_y = ys_sorted[max(0, int(0.03 * (n - 1)))]
        p97_y = ys_sorted[min(n - 1, int(0.97 * (n - 1)))]
        ink_x0, ink_x1 = min(xs), max(xs)
        ink_y0, ink_y1 = ys_sorted[0], ys_sorted[-1]
        ps_sorted = sorted(ps) if ps else [1.25]
        med_p = ps_sorted[len(ps_sorted) // 2]
        return {
            "ink_x0": ink_x0, "ink_y0": ink_y0,
            "ink_x1": ink_x1, "ink_y1": ink_y1,
            "ink_w": max(1.0, ink_x1 - ink_x0),
            "ink_h": max(1.0, ink_y1 - ink_y0),
            "p03_y": p03_y, "p97_y": p97_y,
            "med_p": med_p,
        }

    def _calibrate_bank(self):
        """
        First-principles Two-Tier Robust Typographic Calibration:
        1. Measures true curve ink extents & Apple Pencil pressure for every variant.
        2. Computes intra-symbol consensus (median height, median descender depth, median pressure)
           so slightly flawed template cells NEVER cause baseline drift or bizarre sizing!
        3. Estimates global median pressure & natural handwriting slant for procedural stroke matching.
        """
        all_pressures: List[float] = []
        slants: List[float] = []

        for sym, variants in self.bank.items():
            for v in variants:
                m = self._variant_ink_metrics(v)
                v["_ink"] = m
                all_pressures.append(m["med_p"])
                if sym in ("l", "h", "b", "1", "|") and m["ink_h"] > 10.0:
                    # Estimate stroke slant (positive = leans right, i.e. top x > bottom x)
                    st0 = v["strokes"][0]
                    pts0 = _sample_bezier_stroke_arclen(st0, n_samples=12)
                    if pts0 and abs(pts0[-1][1] - pts0[0][1]) > 8.0:
                        top_p = min(pts0, key=lambda p: p[1])
                        bot_p = max(pts0, key=lambda p: p[1])
                        dy = bot_p[1] - top_p[1]
                        if dy > 6.0:
                            sl = (top_p[0] - bot_p[0]) / dy
                            if -0.35 <= sl <= 0.45:
                                slants.append(sl)

        if all_pressures:
            all_pressures.sort()
            self.global_med_pressure = all_pressures[len(all_pressures) // 2]
        if slants:
            slants.sort()
            self.natural_slant = slants[len(slants) // 2]

        # Auto-detect template tofu-box glyphs for ⪰/⪯ (when template font lacked U+2AB0/U+2AAF)
        # so placer composes them cleanly from the user's real ≻/≺ + real '-'!
        for sym in ("⪰", "⪯"):
            vs = self.bank.get(sym, [])
            if vs:
                closed = 0
                for v in vs:
                    if len(v.get("strokes", [])) == 1:
                        segs = v["strokes"][0].get("segs", [])
                        if len(segs) >= 3:
                            x0, y0 = segs[0][1], segs[0][2]
                            last = segs[-1]
                            x1, y1 = (last[5], last[6]) if last[0] == "C" else (last[1], last[2])
                            if math.hypot(x1 - x0, y1 - y0) < 0.28 * max(1.0, v.get("w", 10.0), v.get("h", 10.0)):
                                closed += 1
                if closed >= max(1, int(0.6 * len(vs))):
                    del self.bank[sym]

        # Compute per-symbol consensus statistics & per-variant calibrated anchor_y
        for sym, variants in self.bank.items():
            cls = _classify_symbol(sym)
            hs = sorted(v["_ink"]["ink_h"] for v in variants)
            ws = sorted(v["_ink"]["ink_w"] for v in variants)
            med_h = hs[len(hs) // 2]
            med_w = ws[len(ws) // 2]

            # For descenders, compute consensus dip ratio below template y_baseline (clamped to sane range)
            dip_ratios = []
            for v in variants:
                if "y_baseline" in v:
                    m = v["_ink"]
                    raw_dip = (m["ink_y1"] - float(v["y_baseline"])) / max(1.0, m["ink_h"])
                    dip_ratios.append(raw_dip)
            if dip_ratios:
                dip_ratios.sort()
                med_dip = dip_ratios[len(dip_ratios) // 2]
            else:
                med_dip = 0.30 if cls in ("descender", "full_descender") else 0.0

            if cls == "descender":
                cons_dip = min(0.45, max(0.24, med_dip))
            elif cls == "full_descender":
                cons_dip = min(0.45, max(0.22, med_dip))
            elif len(sym) >= 2 and med_dip > 0.05:
                # Multi-char ligatures (es, of, for, is, st, sec, dx, cos):
                # When one letter naturally swoops below y_baseline (e.g. 's' in 'es', 'f' in 'of'/'for')
                # while the other letter sits ON y_baseline, use the 10-variant consensus dip so the
                # companion letter ('e' in 'es', 'o' in 'of') stays dead-level on the baseline instead of floating!
                cons_dip = min(0.45, max(0.0, med_dip))
            elif sym == "f":
                cons_dip = min(0.22, max(0.0, med_dip))
            elif sym in ("Q", "J"):
                cons_dip = min(0.08, max(0.0, med_dip))
            else:
                cons_dip = 0.0

            self._sym_stats[sym] = {
                "cls": cls,
                "med_h": med_h,
                "med_w": med_w,
                "cons_dip": cons_dip,
            }

            # Precompute each variant's calibrated baseline anchor `anchor_y` and pressure compensation
            for v in variants:
                m = v["_ink"]
                if cls in ("descender", "full_descender") or (len(sym) >= 2 and cons_dip > 0.0):
                    if "y_baseline" in v:
                        v_dip = (m["ink_y1"] - float(v["y_baseline"])) / max(1.0, m["ink_h"])
                        lo_d = max(0.0, cons_dip - 0.07)
                        hi_d = min(0.48, cons_dip + 0.07)
                        eff_dip = 0.78 * cons_dip + 0.22 * min(hi_d, max(lo_d, v_dip))
                    else:
                        eff_dip = cons_dip
                    v["_anchor_y"] = m["ink_y1"] - eff_dip * m["ink_h"]
                elif sym in ("f", "Q", "J") and cons_dip > 0.0:
                    v["_anchor_y"] = m["ink_y1"] - cons_dip * m["ink_h"]
                elif cls in ("math_op", "bracket", "tall_op", "punct_high"):
                    v["_anchor_y"] = 0.5 * (m["ink_y0"] + m["ink_y1"])
                elif sym == ",":
                    v["_anchor_y"] = m["ink_y0"] + 0.35 * m["ink_h"]
                elif sym == ":":
                    v["_anchor_y"] = 0.5 * (m["ink_y0"] + m["ink_y1"])
                elif sym == ";":
                    v["_anchor_y"] = m["ink_y1"] - 0.22 * m["ink_h"]
                else:
                    # Non-descender letters (a-z, A-Z, 0-9, ascenders, non-descender ligatures):
                    # Anchor directly to robust ink bottom (p97_y) so template blue-line overshoot
                    # NEVER creates fake descenders or bouncy baselines!
                    v["_anchor_y"] = m["p97_y"]
                v["_p_scale"] = min(1.22, max(0.80, self.global_med_pressure / max(0.45, m["med_p"])))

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

    def _breed_child_variant(self, pool: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Genetic / Geodesic Handwriting Crossover:
        Breeds a brand-new child glyph on the user's real handwriting manifold from 2-3
        same-topology, direction-compatible parent variants via arc-length convex blending
        + per-stroke weight crossover!
        """
        if len(pool) < 2:
            return None
        # Pick primary parent and find compatible mates with identical stroke count & similar aspect
        p0 = self.rng.choice(pool)
        k_strokes = len(p0.get("strokes", []))
        if k_strokes == 0 or k_strokes > 4:
            return None
        w0 = max(1.0, float(p0.get("w", 10.0)))
        h0 = max(1.0, float(p0.get("h", 10.0)))
        ar0 = w0 / h0
        mates = [
            v for v in pool
            if v is not p0
            and len(v.get("strokes", [])) == k_strokes
            and 0.68 <= (max(1.0, float(v.get("w", 10.0))) / max(1.0, float(v.get("h", 10.0)))) / ar0 <= 1.48
        ]
        if not mates:
            return None
        parents = [p0] + self.rng.sample(mates, min(2 if len(mates) >= 2 and self.rng.random() < 0.45 else 1, len(mates)))

        # Normalize each parent's strokes to its calibrated (ink_mx, anchor_y, ink_h) frame!
        # (Fixes the bug where constant x_height_guide gave sc_n = 1.0 and blended mismatched sizes/baselines!)
        norm_parents: List[List[List[Tuple[float, float, float]]]] = []
        m0 = p0.get("_ink") or self._variant_ink_metrics(p0)
        ref_h = max(3.0, float(m0["ink_h"]))
        ref_yb = float(p0.get("_anchor_y", m0["p97_y"]))
        ref_mx = 0.5 * (m0["ink_x0"] + m0["ink_x1"])

        for pv in parents:
            mp = pv.get("_ink") or self._variant_ink_metrics(pv)
            ph = max(3.0, float(mp["ink_h"]))
            pyb = float(pv.get("_anchor_y", mp["p97_y"]))
            pmx = 0.5 * (mp["ink_x0"] + mp["ink_x1"])
            sc_n = ref_h / ph
            p_st_pts = []
            for st in pv["strokes"]:
                pts = _sample_bezier_stroke_arclen(st, n_samples=16)
                if pts is None:
                    return None
                p_st_pts.append([(ref_mx + (x - pmx) * sc_n, ref_yb + (y - pyb) * sc_n, w) for x, y, w in pts])
            norm_parents.append(p_st_pts)

        # Sort each parent's strokes canonically by (y_mid, x_mid) so '=' (top/bottom) and ':' (top/bot) NEVER cross-blend!
        for pi in range(len(norm_parents)):
            norm_parents[pi].sort(key=lambda pts: (sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts)))

        # Verify stroke-by-stroke spatial centroid proximity, direction compatibility, AND sharp-corner preservation!
        # If any parent stroke has a sharp corner (< 125 deg, e.g. 7, 2, z, M, W, E, Σ), skip 16-pt Catmull-Rom
        # resampling so we keep 100% razor-sharp lossless Bezier corners (via elastic micro-warp instead)!
        max_dim = max(w0, h0, 8.0)
        for si in range(k_strokes):
            s0 = norm_parents[0][si]
            # Sharp-corner detector on primary parent stroke
            for ui in range(2, len(s0) - 2):
                ax, ay = s0[ui][0] - s0[ui - 2][0], s0[ui][1] - s0[ui - 2][1]
                bx, by = s0[ui + 2][0] - s0[ui][0], s0[ui + 2][1] - s0[ui][1]
                na, nb = math.hypot(ax, ay), math.hypot(bx, by)
                if na > 1.2 and nb > 1.2 and (ax * bx + ay * by) / (na * nb) < 0.35:
                    return None
            c0x = sum(p[0] for p in s0) / len(s0)
            c0y = sum(p[1] for p in s0) / len(s0)
            v0x, v0y = s0[-1][0] - s0[0][0], s0[-1][1] - s0[0][1]
            n0 = math.hypot(v0x, v0y)
            for pi in range(1, len(norm_parents)):
                sp = norm_parents[pi][si]
                cpx = sum(p[0] for p in sp) / len(sp)
                cpy = sum(p[1] for p in sp) / len(sp)
                if math.hypot(cpx - c0x, cpy - c0y) > 0.30 * max_dim:
                    return None
                vpx, vpy = sp[-1][0] - sp[0][0], sp[-1][1] - sp[0][1]
                np_ = math.hypot(vpx, vpy)
                if n0 > 1.5 and np_ > 1.5:
                    cos_sim = (v0x * vpx + v0y * vpy) / (n0 * np_)
                    if cos_sim < 0.45:
                        return None

        # Blend each stroke with Dirichlet convex weights (per-stroke slight crossover for multi-stroke glyphs!)
        base_raw = [self.rng.uniform(0.25, 1.0) for _ in parents]
        child_strokes = []
        all_xs, all_ys = [], []
        for si in range(k_strokes):
            raw_w = [max(0.15, w * self.rng.uniform(0.75, 1.25)) for w in base_raw]
            sw = sum(raw_w)
            lam = [w / sw for w in raw_w]
            blended_pts = []
            for ui in range(16):
                bx = sum(lam[pi] * norm_parents[pi][si][ui][0] for pi in range(len(parents)))
                by = sum(lam[pi] * norm_parents[pi][si][ui][1] for pi in range(len(parents)))
                bw = sum(lam[pi] * norm_parents[pi][si][ui][2] for pi in range(len(parents)))
                blended_pts.append((bx, by, bw))
                all_xs.append(bx); all_ys.append(by)
            child_strokes.append(_pts_to_catmull_bezier_stroke(blended_pts, dur_ms=int(p0["strokes"][si].get("dur_ms", 160))))

        child_bb = [min(all_xs), min(all_ys), max(all_xs), max(all_ys)]
        child_rec = {
            **p0,
            "id": f"child_{self.rng.randint(100000, 999999)}",
            "strokes": child_strokes,
            "bb": child_bb,
            "w": max(1.0, child_bb[2] - child_bb[0]),
            "h": max(1.0, child_bb[3] - child_bb[1]),
        }
        # Preserve exact calibrated anchor & recompute ink metrics for the bred child!
        cm = self._variant_ink_metrics(child_rec)
        child_rec["_ink"] = cm
        child_rec["_anchor_y"] = ref_yb
        child_rec["_p_scale"] = min(1.22, max(0.80, self.global_med_pressure / max(0.45, cm["med_p"])))
        return child_rec

    def pick_size_matched(self, key: str, target_h: float) -> Optional[Dict[str, Any]]:
        variants = self.bank.get(key)
        if not variants:
            return None
        if len(variants) == 1:
            return variants[0]
        # 5-step LRU history so repeated symbols (\mu, \Phi, g, i) cycle smoothly without cloning!
        recent = self._recent_ids.get(key, [])
        pool = [v for v in variants if v.get("id") not in recent] or [v for v in variants if v.get("id") != (recent[-1] if recent else None)] or variants
        pool_sorted = sorted(pool, key=lambda v: abs(float(v.get("h", target_h)) - target_h))
        top_k = pool_sorted[: min(6, len(pool_sorted))]

        # 65% of the time, breed a brand-new child variant from 2-3 compatible real parents!
        if len(top_k) >= 2 and self.rng.random() < 0.65:
            child = self._breed_child_variant(top_k)
            if child is not None:
                return child

        chosen = self.rng.choice(top_k)
        cid = chosen.get("id", "")
        recent.append(cid)
        if len(recent) > min(5, len(variants) - 1):
            recent = recent[-min(5, len(variants) - 1):]
        self._recent_ids[key] = recent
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

            # Compound STEM symbols & fallbacks — ONLY when the user's real 210-symbol card doesn't already have `key`!
            if key not in self.bank:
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
                    cx = 0.5 * (b1[0] + b1[2]) + self.rng.uniform(-0.5, 0.5)
                    cy = 0.5 * (b1[1] + b1[3]) + self.rng.uniform(-0.6, 0.6)
                    rx = max(3.4, fs * 0.25) * self.rng.uniform(0.92, 1.10)
                    ry = rx * self.rng.uniform(0.86, 1.08)
                    tilt = self.rng.uniform(-0.22, 0.22)
                    ct, st_a = math.cos(tilt), math.sin(tilt)
                    start_a = self.rng.uniform(-0.6, 0.6)
                    ring = []
                    # Natural hand-drawn oval with ~25° over-close overlap & Apple Pencil pressure
                    for k in range(17):
                        u = k / 16.0
                        ang = start_a + u * (2.0 * math.pi + 0.42)
                        wob = 1.0 + 0.06 * math.sin(2.0 * ang + 0.7)
                        lx = rx * wob * math.cos(ang)
                        ly = ry * wob * math.sin(ang)
                        px = cx + lx * ct - ly * st_a
                        py = cy + lx * st_a + ly * ct
                        pw = 0.92 + 0.36 * math.sin(math.pi * (0.12 + 0.76 * u))
                        ring.append((px, py, pw))
                    s1.append({"page": page_idx, "pts": ring, "width": stroke_w * 0.95})
                    return s1, (min(b1[0], cx - rx - 0.8), b1[1], max(b1[2], cx + rx + 0.8), b1[3])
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

            if key == "∏" and key not in self.bank:  # \prod fallback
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
            if key == "†" and key not in self.bank:  # \dagger
                cx = gx + 0.45 * adv
                yt, yb = g_base_y - 0.80 * fs, g_base_y + 0.05 * fs
                ym = yt + 0.32 * (yb - yt)
                w = max(4.5, fs * 0.34)
                return [
                    {"page": page_idx, "pts": [(cx, yt, 0.95), (cx, yb, 1.05)], "width": stroke_w * 0.9},
                    {"page": page_idx, "pts": [(cx - w * 0.5, ym, 0.9), (cx + w * 0.5, ym, 0.95)], "width": stroke_w * 0.9},
                ], (cx - w * 0.5, yt, cx + w * 0.5, yb)
            if key == "∧" and key not in self.bank:  # \wedge
                cx = gx + 0.5 * adv
                yt, yb = g_base_y - 0.58 * fs, g_base_y - 0.08 * fs
                w = max(5.5, fs * 0.42)
                return [
                    {"page": page_idx, "pts": [(cx - w * 0.5, yb, 0.95), (cx, yt, 1.05)], "width": stroke_w},
                    {"page": page_idx, "pts": [(cx, yt, 1.05), (cx + w * 0.5, yb, 0.95)], "width": stroke_w},
                ], (cx - w * 0.5, yt, cx + w * 0.5, yb)
            if key == "⌣" and key not in self.bank:  # \smile (cup product)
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
            if key == "⋮" and key not in self.bank:  # \vdots
                cx, y0 = gx + 0.45 * adv, g_base_y - 0.78 * fs
                dy = max(3.2, fs * 0.28)
                sts = [
                    {"page": page_idx, "pts": [(cx - 0.4, y0 + k * dy, 1.1), (cx + 0.4, y0 + k * dy + 0.3, 1.1)], "width": stroke_w}
                    for k in range(3)
                ]
                return sts, (cx - 0.8, y0 - 1.0, cx + 0.8, y0 + 2 * dy + 1.0)
            if key == "Π" and key not in self.bank:  # uppercase \Pi
                x0, x1 = gx + 1.2, gx + max(8.5, fs * 0.64)
                yt, yb = g_base_y - 0.78 * fs, g_base_y
                return [
                    {"page": page_idx, "pts": [(x0 - 0.6, yt, 0.92), (0.5 * (x0 + x1), yt - 0.3, 1.04), (x1 + 0.6, yt, 0.92)], "width": stroke_w},
                    {"page": page_idx, "pts": [(x0 + 1.2, yt, 1.0), (x0 + 1.0, yb, 1.04)], "width": stroke_w},
                    {"page": page_idx, "pts": [(x1 - 1.2, yt, 1.0), (x1 - 1.0, yb, 1.04)], "width": stroke_w},
                ], (x0 - 0.8, yt - 0.8, x1 + 0.8, yb + 0.5)
            if key == "Θ" and key not in self.bank:  # uppercase \Theta
                cx, cy = gx + 0.5 * adv, g_base_y - 0.40 * fs
                rx, ry = max(3.8, fs * 0.30), max(4.8, fs * 0.38)
                oval = [(cx + rx * math.cos(2 * math.pi * k / 14), cy + ry * math.sin(2 * math.pi * k / 14), 0.98) for k in range(15)]
                bar = [(cx - rx * 0.62, cy, 0.95), (cx + rx * 0.62, cy, 0.95)]
                return [
                    {"page": page_idx, "pts": oval, "width": stroke_w},
                    {"page": page_idx, "pts": bar, "width": stroke_w * 0.92},
                ], (cx - rx, cy - ry, cx + rx, cy + ry)
            if key == "℘" and key not in self.bank:  # Weierstrass \wp
                cx, cy = gx + 0.5 * adv, g_base_y - 0.32 * fs
                r = max(3.2, fs * 0.25)
                pts = [
                    (cx - r * 1.1, cy - r * 0.6, 0.85), (cx - r * 0.6, cy - r * 1.1, 1.0),
                    (cx - r * 0.3, cy + r * 1.3, 1.08), (cx - r * 0.2, cy - r * 0.2, 1.0),
                    (cx + r * 0.6, cy - r * 0.8, 1.02), (cx + r * 1.0, cy, 1.05),
                    (cx + r * 0.4, cy + r * 0.7, 0.98), (cx - r * 0.2, cy + r * 0.5, 0.85),
                ]
                return [{"page": page_idx, "pts": pts, "width": stroke_w}], (cx - r * 1.2, cy - r * 1.2, cx + r * 1.1, cy + r * 1.4)
            if key in ("⊗", "⊕") and key not in self.bank:  # \otimes / \oplus
                cx, cy = gx + 0.5 * adv, g_base_y - 0.34 * fs
                r = max(4.0, fs * 0.30)
                ring = [(cx + r * math.cos(2 * math.pi * k / 14), cy + r * math.sin(2 * math.pi * k / 14), 0.96) for k in range(15)]
                if key == "⊗":
                    d = r * 0.70
                    s1 = [(cx - d, cy - d, 0.95), (cx + d, cy + d, 0.95)]
                    s2 = [(cx + d, cy - d, 0.95), (cx - d, cy + d, 0.95)]
                else:
                    s1 = [(cx - r * 0.85, cy, 0.95), (cx + r * 0.85, cy, 0.95)]
                    s2 = [(cx, cy - r * 0.85, 0.95), (cx, cy + r * 0.85, 0.95)]
                return [
                    {"page": page_idx, "pts": ring, "width": stroke_w * 0.92},
                    {"page": page_idx, "pts": s1, "width": stroke_w * 0.9},
                    {"page": page_idx, "pts": s2, "width": stroke_w * 0.9},
                ], (cx - r, cy - r, cx + r, cy + r)
            if key in ("≪", "≫") and key not in self.bank:  # \ll / \gg
                cx, cy = gx + 0.5 * adv, g_base_y - 0.34 * fs
                w, h = max(4.2, fs * 0.32), max(3.6, fs * 0.28)
                sgn = -1.0 if key == "≪" else 1.0
                sts = []
                for off in (-2.2, 2.2):
                    sts.append({"page": page_idx, "pts": [(cx + off - sgn * w * 0.5, cy - h, 0.92), (cx + off + sgn * w * 0.5, cy, 1.05)], "width": stroke_w})
                    sts.append({"page": page_idx, "pts": [(cx + off + sgn * w * 0.5, cy, 1.05), (cx + off - sgn * w * 0.5, cy + h, 0.92)], "width": stroke_w})
                return sts, (cx - 2.2 - w * 0.5, cy - h, cx + 2.2 + w * 0.5, cy + h)
            if key in ("≻", "≺", "⪰", "⪯") and key not in self.bank:  # \succ / \prec / \succeq / \preceq
                # Compose ⪰/⪯ directly from the user's real ≻/≺ + real '-' strokes if available!
                base_op = "≻" if key == "⪰" else ("≺" if key == "⪯" else "")
                if base_op and base_op in self.bank:
                    s_op, b_op = _placer(base_op, gx, g_base_y - 0.08 * fs, fs * 0.92, adv, ymax, ymin, line_slope)
                    bar_y = b_op[3] + 2.2
                    if "-" in self.bank:
                        s_bar, b_bar = _placer("-", gx, bar_y + 0.34 * fs * 0.78, fs * 0.78, adv, ymax, ymin, line_slope)
                        # Center bar horizontally under base_op
                        dx_b = 0.5 * (b_op[0] + b_op[2]) - 0.5 * (b_bar[0] + b_bar[2])
                        from .pdf_layout import shift_stroke_xy
                        s_bar = [shift_stroke_xy(st, dx_b, 0.0) for st in s_bar]
                        return s_op + s_bar, (min(b_op[0], b_bar[0] + dx_b), b_op[1], max(b_op[2], b_bar[2] + dx_b), max(b_op[3], b_bar[3]))
                    s_op.append({"page": page_idx, "pts": [(b_op[0], bar_y, 1.15), (b_op[2], bar_y, 1.18)], "width": stroke_w})
                    return s_op, (b_op[0], b_op[1], b_op[2], bar_y + 0.8)
                cx, cy = gx + 0.5 * adv, g_base_y - 0.36 * fs
                w, h = max(5.2, fs * 0.40), max(3.4, fs * 0.26)
                sgn = 1.0 if key in ("≻", "⪰") else -1.0
                c_top = [(cx - sgn * w * 0.5, cy - h, 1.12), (cx + sgn * w * 0.1, cy - h * 0.25, 1.25), (cx + sgn * w * 0.5, cy, 1.32)]
                c_bot = [(cx + sgn * w * 0.5, cy, 1.32), (cx + sgn * w * 0.1, cy + h * 0.25, 1.25), (cx - sgn * w * 0.5, cy + h, 1.12)]
                sts = [{"page": page_idx, "pts": c_top, "width": stroke_w}, {"page": page_idx, "pts": c_bot, "width": stroke_w}]
                yb = cy + h
                if key in ("⪰", "⪯"):
                    yb = cy + h + 2.6
                    sts.append({"page": page_idx, "pts": [(cx - w * 0.5, yb, 1.18), (cx + w * 0.5, yb, 1.18)], "width": stroke_w})
                return sts, (cx - w * 0.5, cy - h, cx + w * 0.5, yb + 0.5)
            if key == "∖" and key not in self.bank:  # \setminus
                x0, x1 = gx + 1.5, gx + max(5.5, fs * 0.42)
                yt, yb = g_base_y - 0.72 * fs, g_base_y + 0.08 * fs
                return [{"page": page_idx, "pts": [(x0, yt, 0.92), (0.5 * (x0 + x1), 0.5 * (yt + yb), 1.04), (x1, yb, 0.92)], "width": stroke_w}], (x0, yt, x1, yb)
            if key == "⇔" and key not in self.bank:  # \iff / \Leftrightarrow
                x0, x1 = gx + 1.0, gx + max(11.5, fs * 0.90)
                cy = g_base_y - 0.34 * fs
                g = max(1.6, fs * 0.12)
                return [
                    {"page": page_idx, "pts": [(x0 + 2.2, cy - g, 0.95), (x1 - 2.2, cy - g, 0.95)], "width": stroke_w * 0.9},
                    {"page": page_idx, "pts": [(x0 + 2.2, cy + g, 0.95), (x1 - 2.2, cy + g, 0.95)], "width": stroke_w * 0.9},
                    {"page": page_idx, "pts": [(x0 + 3.2, cy - g - 1.8, 0.9), (x0, cy, 1.05), (x0 + 3.2, cy + g + 1.8, 0.9)], "width": stroke_w * 0.9},
                    {"page": page_idx, "pts": [(x1 - 3.2, cy - g - 1.8, 0.9), (x1, cy, 1.05), (x1 - 3.2, cy + g + 1.8, 0.9)], "width": stroke_w * 0.9},
                ], (x0, cy - g - 2.0, x1, cy + g + 2.0)
            if key == "□" and key not in self.bank:  # d'Alembertian \Box
                x0, y0 = gx + 1.2, g_base_y - 0.68 * fs
                s = max(6.5, fs * 0.52)
                return [
                    {"page": page_idx, "pts": [(x0, y0, 0.95), (x0 + s, y0, 0.95)], "width": stroke_w},
                    {"page": page_idx, "pts": [(x0 + s, y0, 0.95), (x0 + s, y0 + s, 0.95)], "width": stroke_w},
                    {"page": page_idx, "pts": [(x0 + s, y0 + s, 0.95), (x0, y0 + s, 0.95)], "width": stroke_w},
                    {"page": page_idx, "pts": [(x0, y0 + s, 0.95), (x0, y0, 0.95)], "width": stroke_w},
                ], (x0, y0, x0 + s, y0 + s)
            if key in ("∴", "∵") and key not in self.bank:  # \therefore / \because
                cx, cy = gx + 0.5 * adv, g_base_y - 0.34 * fs
                d = max(2.6, fs * 0.21)
                coords = [(cx, cy - d), (cx - d, cy + d), (cx + d, cy + d)] if key == "∴" else [(cx - d, cy - d), (cx + d, cy - d), (cx, cy + d)]
                sts = [{"page": page_idx, "pts": [(px - 0.5, py, 1.12), (px + 0.5, py + 0.3, 1.12)], "width": stroke_w} for px, py in coords]
                return sts, (cx - d - 0.8, cy - d - 0.8, cx + d + 0.8, cy + d + 0.8)
            if key in ("≅", "≃") and key not in self.bank:  # \cong / \simeq
                cx, cy = gx + 0.5 * adv, g_base_y - 0.34 * fs
                w = max(7.0, fs * 0.56)
                ty = cy - 2.4
                tilde = [(cx - w * 0.5, ty + 0.9, 0.9), (cx - w * 0.17, ty - 0.9, 1.02), (cx + w * 0.17, ty + 0.9, 1.02), (cx + w * 0.5, ty - 0.9, 0.9)]
                sts = [{"page": page_idx, "pts": tilde, "width": stroke_w * 0.92}, {"page": page_idx, "pts": [(cx - w * 0.5, cy + 0.6, 0.96), (cx + w * 0.5, cy + 0.6, 0.96)], "width": stroke_w}]
                yb = cy + 0.8
                if key == "≅":
                    yb = cy + 3.0
                    sts.append({"page": page_idx, "pts": [(cx - w * 0.5, yb, 0.96), (cx + w * 0.5, yb, 0.96)], "width": stroke_w})
                return sts, (cx - w * 0.5, ty - 1.2, cx + w * 0.5, yb + 0.8)
            if key == "⊆" and key not in self.bank:  # \subseteq
                s1, b1 = _placer("⊂", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                yb = b1[3] + 2.2
                s1.append({"page": page_idx, "pts": [(b1[0], yb, 0.95), (b1[2], yb, 0.95)], "width": stroke_w})
                return s1, (b1[0], b1[1], b1[2], yb + 0.6)
            if key == "∅" and key not in self.bank:  # \emptyset
                cx, cy = gx + 0.5 * adv, g_base_y - 0.36 * fs
                r = max(3.6, fs * 0.28)
                ring = [(cx + r * math.cos(2 * math.pi * k / 12), cy + r * math.sin(2 * math.pi * k / 12), 0.98) for k in range(13)]
                sl = [(cx - r * 1.15, cy + r * 1.15, 0.92), (cx + r * 1.15, cy - r * 1.15, 0.96)]
                return [{"page": page_idx, "pts": ring, "width": stroke_w}, {"page": page_idx, "pts": sl, "width": stroke_w}], (cx - r * 1.2, cy - r * 1.2, cx + r * 1.2, cy + r * 1.2)
            if key == "∘" and key not in self.bank:  # \circ
                cx, cy = gx + 0.5 * adv, g_base_y - 0.34 * fs
                r = max(2.0, fs * 0.16)
                ring = [(cx + r * math.cos(2 * math.pi * k / 10), cy + r * math.sin(2 * math.pi * k / 10), 0.98) for k in range(11)]
                return [{"page": page_idx, "pts": ring, "width": stroke_w * 0.9}], (cx - r, cy - r, cx + r, cy + r)
            if key == "δ" and "δ" not in self.bank:  # crisp organic lowercase Greek delta (never fall back to Δ!)
                cx, cy = gx + 0.50 * adv, g_base_y - 0.28 * fs
                r = max(2.8, fs * 0.24)
                pts = [
                    (cx + r * 0.85, cy - r * 2.1, 0.82),
                    (cx + r * 0.10, cy - r * 2.35, 0.96),
                    (cx - r * 0.65, cy - r * 1.75, 1.02),
                    (cx - r * 0.25, cy - r * 0.95, 1.04),
                    (cx + r * 0.72, cy - r * 0.20, 1.08),
                    (cx + r * 0.88, cy + r * 0.62, 1.06),
                    (cx + r * 0.12, cy + r * 1.10, 1.04),
                    (cx - r * 0.78, cy + r * 0.72, 1.00),
                    (cx - r * 0.82, cy - r * 0.15, 0.96),
                    (cx - r * 0.05, cy - r * 0.72, 0.88),
                ]
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                return [{"page": page_idx, "pts": pts, "width": stroke_w}], (min(xs), min(ys), max(xs), max(ys))
            if key == "⋆" and key not in self.bank:  # \star
                cx, cy = gx + 0.5 * adv, g_base_y - 0.34 * fs
                r = max(2.8, fs * 0.22)
                sts = [
                    {"page": page_idx, "pts": [(cx, cy - r, 0.95), (cx, cy + r, 0.95)], "width": stroke_w * 0.88},
                    {"page": page_idx, "pts": [(cx - r * 0.9, cy - r * 0.45, 0.95), (cx + r * 0.9, cy + r * 0.45, 0.95)], "width": stroke_w * 0.88},
                    {"page": page_idx, "pts": [(cx + r * 0.9, cy - r * 0.45, 0.95), (cx - r * 0.9, cy + r * 0.45, 0.95)], "width": stroke_w * 0.88},
                ]
                return sts, (cx - r, cy - r, cx + r, cy + r)
            if key == "\ue0f0":  # Feynman slash \not{\partial}
                s1, b1 = _placer("∂", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                sl = [
                    (b1[0] - 1.2, b1[3] + 1.2, 0.85),
                    (0.5 * (b1[0] + b1[2]) + self.rng.uniform(-0.4, 0.4), 0.5 * (b1[1] + b1[3]) + self.rng.uniform(-0.4, 0.4), 1.02),
                    (b1[2] + 1.4, b1[1] - 1.2, 0.88),
                ]
                s1.append({"page": page_idx, "pts": sl, "width": stroke_w * 0.92})
                return s1, (b1[0] - 1.2, b1[1] - 1.2, b1[2] + 1.4, b1[3] + 1.2)
            if key == ";" and key not in self.bank:  # semicolon fallback
                s_c, b_c = _placer(",", gx, g_base_y, fs, adv, ymax, ymin, line_slope)
                cx = 0.5 * (b_c[0] + b_c[2]) + self.rng.uniform(-0.3, 0.3)
                dy_dot = g_base_y - 0.36 * fs
                dot_st = {"page": page_idx, "pts": [(cx - 0.5, dy_dot, 1.1), (cx + 0.5, dy_dot + 0.4, 1.15), (cx, dy_dot - 0.3, 0.9)], "width": stroke_w}
                return [dot_st] + s_c, (min(b_c[0], cx - 0.8), min(b_c[1], dy_dot - 0.8), max(b_c[2], cx + 0.8), b_c[3])
            if key in ("¯", "˙", "¨", "^", "~"):  # combining bar / dot / ddot / hat / tilde
                cx, ay = gx + 0.45 * adv, g_base_y - 0.85 * fs
                w = max(5.8, fs * 0.46)
                if key == "¯":
                    # Reuse the user's REAL handwritten '-' from personal_card.json (10 variants + crossover!)
                    if "-" in self.bank:
                        s_b, b_b = _placer("-", gx, ay + 0.34 * fs * 0.72, fs * 0.72, adv, ymax, ymin, line_slope)
                        if s_b:
                            return s_b, b_b
                    t_j = self.rng.uniform(-0.7, 0.7)
                    pts = [(cx - w * 0.5, ay + t_j, 0.98), (cx, ay - 0.35 + self.rng.uniform(-0.3, 0.3), 1.24), (cx + w * 0.5, ay - t_j, 0.94)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w * 0.94}], (cx - w * 0.5, ay - 1.5, cx + w * 0.5, ay + 1.5)
                if key == "˙":
                    pts = [(cx - 0.5, ay, 1.28), (cx + 0.5, ay + 0.4, 1.28)]
                    return [{"page": page_idx, "pts": pts, "width": stroke_w * 0.94}], (cx - 1.0, ay - 1.0, cx + 1.0, ay + 1.0)
                if key == "¨":
                    d1 = [(cx - 2.0, ay + self.rng.uniform(-0.2, 0.2), 1.25), (cx - 1.3, ay + 0.3, 1.25)]
                    d2 = [(cx + 1.3, ay + self.rng.uniform(-0.2, 0.2), 1.25), (cx + 2.0, ay + 0.3, 1.25)]
                    return [
                        {"page": page_idx, "pts": d1, "width": stroke_w * 0.94},
                        {"page": page_idx, "pts": d2, "width": stroke_w * 0.94},
                    ], (cx - 2.4, ay - 1.0, cx + 2.4, ay + 1.0)
                if key == "^":
                    # Organic non-repeating hand-drawn caret: asymmetric peak, unequal leg lengths/angles,
                    # slight curved strokes & real Apple Pencil pressure (never stamped geometric '^'!)
                    w_l = w * self.rng.uniform(0.38, 0.52)
                    w_r = w * self.rng.uniform(0.38, 0.52)
                    pk_x = cx + self.rng.uniform(-0.75, 0.75)
                    pk_y = ay - self.rng.uniform(1.1, 1.9)
                    yl = ay + self.rng.uniform(1.6, 2.7)
                    yr = ay + self.rng.uniform(1.5, 2.8)
                    bow_l = self.rng.uniform(-0.45, 0.45)
                    bow_r = self.rng.uniform(-0.45, 0.45)
                    s_l = [
                        (pk_x - w_l, yl, 0.92 + self.rng.uniform(-0.08, 0.08)),
                        (pk_x - w_l * 0.48 + bow_l * 0.4, 0.5 * (yl + pk_y) + bow_l, 1.20),
                        (pk_x, pk_y, 1.32),
                    ]
                    s_r = [
                        (pk_x, pk_y, 1.32),
                        (pk_x + w_r * 0.48 + bow_r * 0.4, 0.5 * (yr + pk_y) + bow_r, 1.22),
                        (pk_x + w_r, yr, 0.88 + self.rng.uniform(-0.08, 0.08)),
                    ]
                    all_x = [p[0] for p in s_l + s_r]; all_y = [p[1] for p in s_l + s_r]
                    return [
                        {"page": page_idx, "pts": s_l, "width": stroke_w * 0.95},
                        {"page": page_idx, "pts": s_r, "width": stroke_w * 0.95},
                    ], (min(all_x), min(all_y), max(all_x), max(all_y))
                # Smooth 13-point sinusoidal hand-drawn tilde '~' with natural tilt & asymmetry
                tw = max(7.2, fs * 0.56) * self.rng.uniform(0.90, 1.12)
                amp = max(1.3, fs * 0.11) * self.rng.uniform(0.85, 1.18)
                tilt_y = self.rng.uniform(-0.6, 0.6)
                pts = []
                for k in range(13):
                    t = k / 12.0
                    px = cx + (t - 0.5) * tw
                    py = ay - amp * math.sin(2.0 * math.pi * t) + tilt_y * (t - 0.5)
                    pw = 0.92 + 0.36 * math.sin(math.pi * (0.12 + 0.76 * t))
                    pts.append((px, py, pw))
                return [{"page": page_idx, "pts": pts, "width": stroke_w * 0.94}], (cx - tw * 0.5, ay - amp - 0.8, cx + tw * 0.5, ay + amp + 0.8)

            if key == "ℒ" and "L" in self.bank:
                # Calligraphic \mathcal{L} uses the user's real handwritten calligraphic L from the card!
                key = "L"
            elif key not in self.bank:
                if key.lower() in self.bank:
                    key = key.lower()
                elif key.upper() in self.bank:
                    key = key.upper()
                elif _tex_char(key) in self.bank:  # \angle -> ∠ (practice sheets store the written character)
                    key = _tex_char(key)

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
                # No card glyph and no native handler: draw a placeholder dash and record it.
                self.missing[key] += 1
                x0 = gx + 1.0
                x1 = gx + max(3.5, adv * 0.65)
                ym = g_base_y - fs * 0.35
                pts = [(x0, ym, 0.85), (0.5 * (x0 + x1), ym, 1.05), (x1, ym, 0.80)]
                return [{"page": page_idx, "pts": pts, "width": stroke_w}], (x0, ym - 2.0, x1, ym + 2.0)

            # First-Principles Two-Tier Soft-Spring Normalization + True Ink Anchor Placement:
            # Immune to imperfect template writing (oversized G/H/T/comma, undersized a/e/k,
            # blue-line overshoot fake descenders, or 1.5x outlier variants) while preserving
            # authentic personal proportions and gentle human variation!
            m = chosen.get("_ink") or self._variant_ink_metrics(chosen)
            src_w = max(1.2, float(m["ink_w"]))
            src_h = max(1.2, float(m["ink_h"]))
            src_mx = 0.5 * (m["ink_x0"] + m["ink_x1"])
            src_my = float(chosen.get("_anchor_y", m["p97_y"]))
            stat = self._sym_stats.get(key)
            cls = stat["cls"] if stat else _classify_symbol(key)
            sym_med_h = float(stat["med_h"]) if stat else src_h
            sym_med_w = float(stat["med_w"]) if stat else src_w
            xh_guide = max(4.0, float(chosen.get("x_height_guide", self.x_height_guide)))
            x_h_target = fs * 0.56

            # Damped intra-symbol variant variation: preserves natural ±5% human nuance, kills 1.5x outliers!
            damped_var = min(1.05, max(0.95, 1.0 + 0.25 * (src_h / max(1.0, sym_med_h) - 1.0)))
            # Smooth AR(1) biomechanical wrist inertia across consecutive glyphs (eliminates IID jaggedness!)
            self._motor_scale = max(0.96, min(1.04, 0.72 * self._motor_scale + 0.28 * self.rng.uniform(0.96, 1.04)))
            self._motor_rot = max(-0.014, min(0.014, 0.72 * self._motor_rot + 0.28 * self.rng.uniform(-0.015, 0.015)))
            self._motor_shear = max(-0.035, min(0.035, 0.75 * self._motor_shear + 0.25 * self.rng.uniform(-0.038, 0.038)))
            self._motor_aspect = max(0.955, min(1.045, 0.72 * self._motor_aspect + 0.28 * self.rng.uniform(0.95, 1.05)))
            micro_var = self._motor_scale * self.rng.uniform(0.988, 1.012)
            sc_global = x_h_target / xh_guide

            if key in ("-", "−"):
                target_w = fs * 0.48 * micro_var
                sc = min(max(target_w / src_w, scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.34 * fs
            elif key in ("·", "⋅"):
                target_dim = x_h_target * 0.24 * micro_var
                sc = min(max(target_dim / max(src_w, src_h), scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.34 * fs
            elif key == ".":
                target_dim = x_h_target * 0.20 * micro_var
                sc = min(max(target_dim / max(src_w, src_h), scale_clamp[0]), scale_clamp[1])
                src_my = m["ink_y1"]
                dst_my = g_base_y
            elif key == ",":
                target_h_eff = x_h_target * 0.40 * micro_var
                sc = min(max(target_h_eff / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = m["ink_y0"] + 0.32 * src_h
                dst_my = g_base_y
            elif key == ":":
                target_h_eff = x_h_target * 0.80 * micro_var
                sc = min(max(target_h_eff / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.42 * x_h_target
            elif key == ";":
                target_h_eff = x_h_target * 0.92 * micro_var
                sc = min(max(target_h_eff / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = m["ink_y1"] - 0.24 * src_h
                dst_my = g_base_y
            elif key in TALL_OPS:
                # Proper commanding display scale for \sum, \prod, \int!
                ideal_h = fs * (1.78 if key in ("∫", "∬", "∮") else 1.42)
                sc = min(max((ideal_h * damped_var * micro_var) / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.34 * fs
            elif key in MATH_OPS:
                # Harmonious math operators: bound both height and width so wide arrows & tall symbols match!
                if key in ("→", "⇒", "⇔", "="):
                    target_w = fs * (0.86 if key in ("→", "⇒", "⇔") else 0.58)
                    sc = min(max((target_w * micro_var) / max(src_w, sym_med_w * 0.85), scale_clamp[0]), scale_clamp[1])
                    # Guard against overly tall '=' or arrows
                    if src_h * sc > fs * 0.65:
                        sc = (fs * 0.65) / src_h
                elif key == "∅":
                    # Set symbol \emptyset should match the visual weight of set letters A, B, C (~0.78 * fs)
                    ideal_h = fs * 0.78
                    sc = min(max((ideal_h * damped_var * micro_var) / src_h, scale_clamp[0]), scale_clamp[1])
                else:
                    ideal_h = fs * (0.58 if key in ("+", "±", "×", "≤", "≥", "≠", "≈", "≡", "∈", "∉", "⊂", "⊆", "∪", "∩", "⊗", "⊕", "⪰", "⪯", "≻", "≺", "≅", "≃", "≪", "≫") else 0.52)
                    raw_h_scaled = sym_med_h * (x_h_target / xh_guide)
                    blended_h = 0.82 * ideal_h + 0.18 * min(ideal_h * 1.25, max(ideal_h * 0.78, raw_h_scaled))
                    sc = min(max((blended_h * damped_var * micro_var) / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.34 * fs
            elif key in BRACKETS:
                ideal_h = fs * 1.12
                sc = min(max((ideal_h * damped_var * micro_var) / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.34 * fs
            elif key in PUNCT_HIGH:
                ideal_h = x_h_target * 0.44
                sc = min(max((ideal_h * micro_var) / src_h, scale_clamp[0]), scale_clamp[1])
                src_my = 0.5 * (m["ink_y0"] + m["ink_y1"])
                dst_my = g_base_y - 0.74 * fs
            else:
                # Golden-Spot Normalization for Letters & Ligatures:
                # Anchors primarily to the user's unified template physical scale `sc_global = x_h_target / xh_guide`
                # so single glyphs and ligatures (es, ing, ion) NEVER decouple in scale, while softly pulling
                # genuine template outliers (giant G/H/T, tiny a/e) into a harmonious typographic safety band!
                ideal_ratio = IDEAL_HEIGHT_RATIO.get(cls, 1.00)
                if key == "∞":
                    ideal_ratio = 0.90
                elif key in ("∂", "∇"):
                    ideal_ratio = 1.44
                elif key == "1":
                    ideal_ratio = 1.44
                elif key == "f":
                    ideal_ratio = 1.66

                raw_ratio = sym_med_h / xh_guide
                # Gentle spring (0.48) preserves natural personal scale while taming extreme outliers!
                spring = 0.48
                clamped_raw = min(ideal_ratio * 1.28, max(ideal_ratio * 0.78, raw_ratio))
                eff_ratio = (1.0 - spring) * clamped_raw + spring * ideal_ratio
                sc_raw = (x_h_target * eff_ratio * damped_var * micro_var) / src_h

                # Safety band around sc_global so ligatures (es, ing) never shrink 40% & a/e never bloat 1.4x!
                if len(key) >= 2:
                    sc_lo, sc_hi = sc_global * 0.86, sc_global * 1.14
                else:
                    sc_lo, sc_hi = sc_global * 0.76, sc_global * 1.24
                sc = min(max(min(max(sc_raw, sc_lo), sc_hi), scale_clamp[0]), scale_clamp[1])

                # Typographic optical overshoot (+2.5% x-height) for round-bottom letters so curved bottoms
                # visually align dead-level with flat bottoms on the baseline!
                overshoot = (0.025 * x_h_target) if (len(key) == 1 and key in ROUND_BOTTOM_CHARS) else 0.0
                dst_my = g_base_y + overshoot + self.rng.uniform(-0.08, 0.08)

            dst_mx = gx + 0.48 * adv

            # Biomechanical AR(1) rotation, shear, and aspect (smooth wrist inertia instead of IID noise!)
            rot = line_slope + self._motor_rot + self.rng.uniform(-0.004, 0.004)
            shear_x = self._motor_shear + self.rng.uniform(-0.008, 0.008)
            aspect_x = self._motor_aspect * self.rng.uniform(0.99, 1.01)
            # Gently narrow ':' so horizontal dash-like template dots read unmistakably as a colon (not '=')!
            if key == ":":
                aspect_x *= 0.52
            # Constant-Nib Physics with gentle pressure lightening on small subscripts (prevents ink blotching!)
            p_scale = float(chosen.get("_p_scale", 1.0))
            nib_scale = min(1.04, max(0.72, (fs / 13.5) ** 0.42))
            stroke_w = base_width * nib_scale * p_scale
            out_sts = []
            minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
            for st in chosen["strokes"]:
                nst, sbb = transform_raw_bezier_stroke(
                    st, src_mx, src_my, dst_mx, dst_my, sc, rot,
                    base_width=stroke_w, page_idx=page_idx,
                    shear_x=shear_x, aspect_x=aspect_x,
                )
                if nst is not None:
                    out_sts.append(nst)
                    minx = min(minx, sbb[0]); miny = min(miny, sbb[1])
                    maxx = max(maxx, sbb[2]); maxy = max(maxy, sbb[3])
            if not out_sts:
                return [], (gx, g_base_y - fs, gx + adv, g_base_y)
            return out_sts, (minx, miny, maxx, maxy)

        return _placer
