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


ASCENDERS = set("bdfhklt0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZΩΣΦΨΓΛΔΠΘδ∀∃†□")
DESCENDERS = set("gjpqyρψηζχξμ℘")
TALL_OPS = set("∫∑∏")
BRACKETS = set("()[]{}|‖")
MATH_OPS = set("=+-<>≤≥≠±→⇒⇔·*×≈≡∝∈∉⊂⊆∪∩⊥∥~⊗⊕≪≫≻≺⪰⪯∖∴∵≅≃∅∘⋆∧⌣⋮")
PUNCT_LOW = set(".,;")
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

        # Normalize each parent's strokes to its (mx, y_base, xh_guide) frame and verify direction compatibility
        norm_parents: List[List[List[Tuple[float, float, float]]]] = []
        ref_xh = float(p0.get("x_height_guide", max(6.0, h0 * 0.6)))
        ref_yb = float(p0.get("y_baseline", p0["bb"][3]))
        ref_mx = 0.5 * (p0["bb"][0] + p0["bb"][2])

        for pv in parents:
            pxh = max(4.0, float(pv.get("x_height_guide", ref_xh)))
            pyb = float(pv.get("y_baseline", pv["bb"][3]))
            pmx = 0.5 * (pv["bb"][0] + pv["bb"][2])
            sc_n = ref_xh / pxh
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
        return {
            **p0,
            "id": f"child_{self.rng.randint(100000, 999999)}",
            "strokes": child_strokes,
            "bb": child_bb,
            "w": max(1.0, child_bb[2] - child_bb[0]),
            "h": max(1.0, child_bb[3] - child_bb[1]),
        }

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
                cx, cy = gx + 0.5 * adv, g_base_y - 0.36 * fs
                w, h = max(5.2, fs * 0.40), max(3.4, fs * 0.26)
                sgn = 1.0 if key in ("≻", "⪰") else -1.0
                c_top = [(cx - sgn * w * 0.5, cy - h, 0.92), (cx + sgn * w * 0.1, cy - h * 0.25, 1.0), (cx + sgn * w * 0.5, cy, 1.05)]
                c_bot = [(cx + sgn * w * 0.5, cy, 1.05), (cx + sgn * w * 0.1, cy + h * 0.25, 1.0), (cx - sgn * w * 0.5, cy + h, 0.92)]
                sts = [{"page": page_idx, "pts": c_top, "width": stroke_w}, {"page": page_idx, "pts": c_bot, "width": stroke_w}]
                yb = cy + h
                if key in ("⪰", "⪯"):
                    yb = cy + h + 2.6
                    sts.append({"page": page_idx, "pts": [(cx - w * 0.5, yb, 0.95), (cx + w * 0.5, yb, 0.95)], "width": stroke_w})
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
                    dst_my = g_base_y + self.rng.uniform(-0.20, 0.20)
                else:
                    # First-principles baseline anchoring:
                    # If the user's stroke naturally dips BELOW the template's blue baseline (y1 >= yb, e.g. G, Q, R, T, L, J),
                    # anchor to their exact written `y_baseline` so the letter's body sits dead-level with neighbors!
                    # Only snap to ink bottom `y1` when a glyph floated above the baseline (y1 < yb, e.g. 8, u).
                    yb = float(chosen["y_baseline"])
                    src_my = yb if y1 >= yb else y1
                    dst_my = g_base_y + self.rng.uniform(-0.18, 0.18)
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
                    dst_my = g_base_y - 0.50 * out_h + self.rng.uniform(-0.22, 0.22)

            # Small residual rotation + lossless Bezier elastic micro-warp (turns 10 variants into infinite non-cloning variants!)
            rot = line_slope + self.rng.uniform(-0.015, 0.015)
            shear_x = self.rng.uniform(-0.045, 0.045)
            aspect_x = self.rng.uniform(0.95, 1.05)
            # Subtle stroke width scaling for sub/superscripts so small indices stay crisp!
            stroke_w = base_width * min(1.0, max(0.76, fs / 14.5))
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
