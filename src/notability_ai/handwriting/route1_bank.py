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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from notability_ai.handwriting import engine_knobs, glyph_ratios, hbar_bank, variant_filter, wild_bank
from notability_ai.handwriting.strokes import sample_bezier_stroke_arclen, shift_stroke_xy, stroke_pts

from .symbols import (
    ASCENDERS,
    BRACKETS,
    DESCENDERS,
    IDEAL_HEIGHT_RATIO,
    MATH_OPS,
    PUNCT_HIGH,
    PUNCT_LOW,
    ROUND_BOTTOM_CHARS,
    SYMBOL_NAME_MAP,
    TALL_OPS,
    classify_symbol,
    tex_char,
)

# Card glyphs whose straight horizontal strokes E2 (`hbar_mode="bank"`) redraws with harvested real bars.
HBAR_GLYPHS = frozenset("=-−+±≠≡→⇒")
LOOSE_BAR_GLYPHS = frozenset("=-−+±≡")  # no arrow heads to lose: every flat-ish stroke is a bar (knob hbar_loose)
# Glyphs told apart from a twin mostly by size (o/O/0, x/X/×, comma/apostrophe ...): knob jit_twins scales their
# per-glyph rigid jitter, which otherwise turns a small o into O or a comma into an apostrophe.
SIZE_TWINS = frozenset("cCoO0sSuUvVwWxX×zZpPkK,.'`;:·⋅")


def _pts_to_catmull_bezier_stroke(pts: list[tuple[float, float, float]], dur_ms: int = 160) -> dict[str, Any]:
    """Exact C1-smooth Catmull-Rom -> native Notability cubic Bezier conversion (zero fitting distortion)."""
    ox, oy, w0 = pts[0]
    segs: list[list[Any]] = [["M", 0.0, 0.0, w0]]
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
    st: dict[str, Any],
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
    below_stretch: float = 1.0,
) -> tuple[dict[str, Any] | None, tuple[float, float, float, float]]:
    """Exact mathematically lossless affine + elastic micro-warp on native Notability cubic Bezier segments.
    below_stretch != 1 additionally stretches control points below the anchor line (piecewise-linear, continuous)."""
    cr, sr = math.cos(rot), math.sin(rot)
    ox, oy = float(st["ox"]), float(st["oy"])

    def xform(x_abs: float, y_abs: float):
        rx = x_abs - src_mx
        ry = y_abs - src_my
        if ry > 0.0 and below_stretch != 1.0:
            ry *= below_stretch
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
            xs.append(x)
            ys.append(y)
        elif cmd == "C":
            c1x, c1y = xform(ox + seg[1], oy + seg[2])
            c2x, c2y = xform(ox + seg[3], oy + seg[4])
            x, y = xform(ox + seg[5], oy + seg[6])
            w = float(seg[7]) if 0.2 < float(seg[7]) < 5.0 else 1.2
            abs_cmds.append(("C", c1x, c1y, c2x, c2y, x, y, w))
            xs.extend([c1x, c2x, x])
            ys.extend([c1y, c2y, y])
        elif cmd == "L":
            x, y = xform(ox + seg[1], oy + seg[2])
            w = float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.2
            px, py = (abs_cmds[-1][-3], abs_cmds[-1][-2]) if abs_cmds else (x, y)
            abs_cmds.append(("C", px + (x - px) / 3.0, py + (y - py) / 3.0, px + 2 * (x - px) / 3.0, py + 2 * (y - py) / 3.0, x, y, w))
            xs.append(x)
            ys.append(y)

    if not abs_cmds:
        return None, (0.0, 0.0, 0.0, 0.0)
    new_ox, new_oy = abs_cmds[0][1], abs_cmds[0][2]
    rel_cmds = [
        ("M", c[1] - new_ox, c[2] - new_oy, c[3])
        if c[0] == "M"
        else ("C", c[1] - new_ox, c[2] - new_oy, c[3] - new_ox, c[4] - new_oy, c[5] - new_ox, c[6] - new_oy, c[7])
        for c in abs_cmds
    ]
    return {
        "page": page_idx,
        "raw_bezier": (new_ox, new_oy, rel_cmds),
        "width": base_width,
        "dur_ms": int(st.get("dur_ms", 160)),
    }, (min(xs), min(ys), max(xs), max(ys))


def _estimate_slant(v: dict[str, Any]) -> float | None:
    """Stroke slant of a tall glyph (positive = leans right), or None if unreliable."""
    pts0 = sample_bezier_stroke_arclen(v["strokes"][0], n_samples=12)
    if not pts0 or abs(pts0[-1][1] - pts0[0][1]) <= 8.0:
        return None
    top_p = min(pts0, key=lambda p: p[1])
    bot_p = max(pts0, key=lambda p: p[1])
    dy = bot_p[1] - top_p[1]
    if dy <= 6.0:
        return None
    sl = (top_p[0] - bot_p[0]) / dy
    return sl if -0.35 <= sl <= 0.45 else None


def _variant_lean(v: dict[str, Any]) -> float | None:
    """Lean (tan, + = top right) of a variant's near-vertical ink, length-weighted; None if it has almost none."""
    num = den = 0.0
    for st in v.get("strokes", []):
        pts = sample_bezier_stroke_arclen(st, n_samples=24)
        for (x0, y0, *_), (x1, y1, *_) in zip(pts, pts[1:]):
            dx, dy = x1 - x0, y1 - y0
            if abs(dy) > 1.5 * abs(dx):
                if dy > 0:  # orient upward (y grows downward)
                    dx, dy = -dx, -dy
                seg = math.hypot(dx, dy)
                num += seg * math.atan2(dx, -dy)
                den += seg
    return math.tan(num / den) if den > 0 else None


_SPECIAL_IDEAL_RATIO = {"∞": 0.90, "∂": 1.44, "∇": 1.44, "1": 1.44, "f": 1.66}


def _ideal_ratio(key: str, cls: str, table: str) -> float:
    """Target height / x-height for a letter-like glyph: built-in ideals, or a fitted glyph_ratios table.
    The table applies to letters (and letter ligatures) only: real notes write digits near x-height, which would make
    1 vs l and 0 vs o differ by shape alone, so digits keep the built-in ideals."""
    if table and key.isalpha():
        sym_r, cls_r = glyph_ratios.load(table)
        if key in sym_r:
            return sym_r[key]
        if key not in _SPECIAL_IDEAL_RATIO and cls in cls_r:
            return cls_r[cls]
    return _SPECIAL_IDEAL_RATIO.get(key, IDEAL_HEIGHT_RATIO.get(cls, 1.00))


def _is_closed_glyph(v: dict[str, Any]) -> bool:
    """True for a single-stroke template glyph whose stroke starts and ends at the same point."""
    if len(v.get("strokes", [])) != 1:
        return False
    segs = v["strokes"][0].get("segs", [])
    if len(segs) < 3:
        return False
    x0, y0 = segs[0][1], segs[0][2]
    last = segs[-1]
    x1, y1 = (last[5], last[6]) if last[0] == "C" else (last[1], last[2])
    return math.hypot(x1 - x0, y1 - y0) < 0.28 * max(1.0, v.get("w", 10.0), v.get("h", 10.0))


def _consensus_dip(sym: str, cls: str, variants: list[dict[str, Any]]) -> float:
    """Per-symbol descender depth (fraction of ink height below the template baseline)."""
    dip_ratios = []
    for v in variants:
        if "y_baseline" in v:
            m = v["_ink"]
            dip_ratios.append((m["ink_y1"] - float(v["y_baseline"])) / max(1.0, m["ink_h"]))
    if dip_ratios:
        dip_ratios.sort()
        med_dip = dip_ratios[len(dip_ratios) // 2]
    else:
        med_dip = 0.30 if cls in ("descender", "full_descender") else 0.0

    if cls == "descender":
        return min(0.45, max(0.24, med_dip))
    if cls == "full_descender":
        return min(0.45, max(0.22, med_dip))
    if len(sym) >= 2 and med_dip > 0.05:
        # Multi-char ligatures (es, of, for, is, st, sec, dx, cos): one letter swoops below the
        # baseline while the companion sits on it, so the consensus dip keeps the companion level.
        return min(0.45, max(0.0, med_dip))
    if sym == "f":
        return min(0.22, max(0.0, med_dip))
    if sym in ("Q", "J"):
        return min(0.08, max(0.0, med_dip))
    return 0.0


def _calibrated_anchor_y(sym: str, cls: str, cons_dip: float, v: dict[str, Any]) -> float:
    """Baseline anchor y for one variant, robust to template blue-line overshoot."""
    m = v["_ink"]
    if cls in ("descender", "full_descender") or (len(sym) >= 2 and cons_dip > 0.0):
        if "y_baseline" in v:
            v_dip = (m["ink_y1"] - float(v["y_baseline"])) / max(1.0, m["ink_h"])
            lo_d = max(0.0, cons_dip - 0.07)
            hi_d = min(0.48, cons_dip + 0.07)
            eff_dip = 0.78 * cons_dip + 0.22 * min(hi_d, max(lo_d, v_dip))
        else:
            eff_dip = cons_dip
        return m["ink_y1"] - eff_dip * m["ink_h"]
    if sym in ("f", "Q", "J") and cons_dip > 0.0:
        return m["ink_y1"] - cons_dip * m["ink_h"]
    if cls in ("math_op", "bracket", "tall_op", "punct_high"):
        return 0.5 * (m["ink_y0"] + m["ink_y1"])
    if sym == ",":
        return m["ink_y0"] + 0.35 * m["ink_h"]
    if sym == ":":
        return 0.5 * (m["ink_y0"] + m["ink_y1"])
    if sym == ";":
        return m["ink_y1"] - 0.22 * m["ink_h"]
    # Non-descender letters: anchor to robust ink bottom so template overshoot never fakes descenders.
    return m["p97_y"]


def _has_sharp_corner(s0: list[tuple[float, float, float]]) -> bool:
    """True if a sampled stroke bends by more than ~110 degrees somewhere (keep exact Bezier corners)."""
    for ui in range(2, len(s0) - 2):
        ax, ay = s0[ui][0] - s0[ui - 2][0], s0[ui][1] - s0[ui - 2][1]
        bx, by = s0[ui + 2][0] - s0[ui][0], s0[ui + 2][1] - s0[ui][1]
        na, nb = math.hypot(ax, ay), math.hypot(bx, by)
        if na > 1.2 and nb > 1.2 and (ax * bx + ay * by) / (na * nb) < 0.35:
            return True
    return False


def _parents_compatible(norm_parents: list[list[list[tuple[float, float, float]]]], k_strokes: int, p0: dict[str, Any]) -> bool:
    """Stroke-by-stroke centroid proximity and direction agreement across normalized parents."""
    w0 = max(1.0, float(p0.get("w", 10.0)))
    h0 = max(1.0, float(p0.get("h", 10.0)))
    max_dim = max(w0, h0, 8.0)
    for si in range(k_strokes):
        s0 = norm_parents[0][si]
        if _has_sharp_corner(s0):
            return False
        c0x = sum(p[0] for p in s0) / len(s0)
        c0y = sum(p[1] for p in s0) / len(s0)
        v0x, v0y = s0[-1][0] - s0[0][0], s0[-1][1] - s0[0][1]
        n0 = math.hypot(v0x, v0y)
        for pi in range(1, len(norm_parents)):
            sp = norm_parents[pi][si]
            cpx = sum(p[0] for p in sp) / len(sp)
            cpy = sum(p[1] for p in sp) / len(sp)
            if math.hypot(cpx - c0x, cpy - c0y) > 0.30 * max_dim:
                return False
            vpx, vpy = sp[-1][0] - sp[0][0], sp[-1][1] - sp[0][1]
            np_ = math.hypot(vpx, vpy)
            if n0 > 1.5 and np_ > 1.5:
                cos_sim = (v0x * vpx + v0y * vpy) / (n0 * np_)
                if cos_sim < 0.45:
                    return False
    return True


def _merge_bbox(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _axis(fs: float) -> float:
    """Math axis height above the baseline (knob math_axis x font size): centre of = + - brackets and big operators."""
    return engine_knobs.current().math_axis * fs


def _clamp_scale(value: float, clamp: tuple[float, float]) -> float:
    return min(max(value, clamp[0]), clamp[1])


@dataclass(frozen=True)
class _GlyphCell:
    """One glyph slot on a line: position, font size, advance and placement constants."""

    gx: float
    g_base_y: float
    fs: float
    adv: float
    ymax: float
    ymin: float
    line_slope: float
    base_width: float
    scale_clamp: tuple[float, float]
    page_idx: int

    def pen_width(self, floor: float) -> float:
        return self.base_width * min(1.0, max(floor, self.fs / 14.5))

    def stroke(self, pts: list[tuple[float, float, float]], width: float) -> dict[str, Any]:
        return {"page": self.page_idx, "pts": pts, "width": width}


@dataclass(frozen=True)
class _GlyphFit:
    """Source-variant measurements used to choose the scale of a bank glyph."""

    ink: dict[str, float]
    src_w: float
    src_h: float
    src_my: float
    cls: str
    sym_med_h: float
    sym_med_w: float
    xh_guide: float
    x_h_target: float
    sc_global: float
    damped_var: float


class LosslessPersonalBank:
    """Multi-variant lossless Bezier glyph/word bank with size-matched sampling."""

    def __init__(self, labeled_bank_path: str | None = None, seed: int = 20261208):
        self.rng = random.Random(seed)
        self.bank: dict[str, list[dict[str, Any]]] = {}
        self._recent_ids: dict[str, list[str]] = {}
        self.median_x_height: float = 11.0
        self.x_height_guide: float = 13.2
        self.global_med_pressure: float = 1.32
        self.natural_slant: float = 0.05
        self._sym_stats: dict[str, dict[str, float]] = {}
        self._sym_lean: dict[str, float] = {}  # lazy per-symbol median card lean (tan), for the deslant knob
        # Symbols that had no card glyph and were drawn as a placeholder dash (reset per build).
        self.missing: Counter = Counter()
        # Biomechanical AR(1) wrist-inertia state (low-frequency smooth drift across consecutive glyphs!)
        self._motor_rot: float = 0.0
        self._motor_shear: float = 0.0
        self._motor_aspect: float = 1.0
        self._motor_scale: float = 1.0
        # Wild in-context variants (knob p_wild), calibrated against this card; keyed by the knobs that select them.
        self._wild: dict[str, list[dict[str, Any]]] = {}
        self._wild_key: tuple | None = None
        # True while the tex engine writes a \text run (prose knobs text_wild / text_jit / text_deslant_deg)
        self.text_run: bool = False
        # > 0 while the tex engine writes a script, fraction part or accent base (knob wild_ctx="base": no wild glyphs)
        self.wild_block: int = 0
        # The card file this bank was loaded from (variant_filter is keyed by its content; None = no filtering)
        self._card_path: Path | None = None
        if labeled_bank_path and Path(labeled_bank_path).exists():
            self.load(labeled_bank_path)

    def load(self, path: str):
        p = Path(path)
        if p.suffix == ".json":
            # Curated Penmark-style Virtual Handwriting Card (`personal_card.json`)
            obj = json.loads(p.read_text(encoding="utf-8"))
            self._card_path = p
            self.median_x_height = float(obj.get("median_x_height", 11.0))
            self.x_height_guide = float(obj.get("x_height_guide", self.median_x_height))
            for sym, variants in obj.get("symbols", {}).items():
                if variants:
                    self.bank[sym] = list(variants)
            self._calibrate_bank()
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                lbl = rec.get("label")
                if lbl and self._plausible_shape(lbl, rec):
                    self.bank.setdefault(lbl, []).append(rec)
        self._calibrate_bank()

    @staticmethod
    def _variant_ink_metrics(v: dict[str, Any]) -> dict[str, float]:
        """Compute true ink bounding box, robust percentiles, and median pressure directly on curves."""
        xs: list[float] = []
        ys: list[float] = []
        ps: list[float] = []
        for st in v.get("strokes", []):
            pts = sample_bezier_stroke_arclen(st, n_samples=16)
            if pts:
                for x, y, w in pts:
                    xs.append(x)
                    ys.append(y)
                    if 0.2 < w < 5.0:
                        ps.append(w)
        if not ys:
            x0, y0, x1, y1 = v.get("bb", [0.0, 0.0, 10.0, 10.0])
            return {
                "ink_x0": float(x0),
                "ink_y0": float(y0),
                "ink_x1": float(x1),
                "ink_y1": float(y1),
                "ink_w": max(1.0, float(x1 - x0)),
                "ink_h": max(1.0, float(y1 - y0)),
                "p03_y": float(y0),
                "p97_y": float(y1),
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
            "ink_x0": ink_x0,
            "ink_y0": ink_y0,
            "ink_x1": ink_x1,
            "ink_y1": ink_y1,
            "ink_w": max(1.0, ink_x1 - ink_x0),
            "ink_h": max(1.0, ink_y1 - ink_y0),
            "p03_y": p03_y,
            "p97_y": p97_y,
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
        all_pressures, slants = self._measure_variants()
        if all_pressures:
            all_pressures.sort()
            self.global_med_pressure = all_pressures[len(all_pressures) // 2]
        if slants:
            slants.sort()
            self.natural_slant = slants[len(slants) // 2]
        self._drop_tofu_inequality_glyphs()
        for sym, variants in self.bank.items():
            self._calibrate_symbol(sym, variants)

    def _measure_variants(self) -> tuple[list[float], list[float]]:
        """Attach ink metrics to every variant; collect median pressures and tall-glyph slants."""
        all_pressures: list[float] = []
        slants: list[float] = []
        for sym, variants in self.bank.items():
            for v in variants:
                m = self._variant_ink_metrics(v)
                v["_ink"] = m
                all_pressures.append(m["med_p"])
                if sym in ("l", "h", "b", "1", "|") and m["ink_h"] > 10.0:
                    sl = _estimate_slant(v)
                    if sl is not None:
                        slants.append(sl)
        return all_pressures, slants

    def _drop_tofu_inequality_glyphs(self):
        """Drop template ⪰/⪯ cells drawn as closed tofu boxes so the placer composes them from ≻/≺ + '-'."""
        for sym in ("⪰", "⪯"):
            vs = self.bank.get(sym, [])
            if vs:
                closed = sum(1 for v in vs if _is_closed_glyph(v))
                if closed >= max(1, int(0.6 * len(vs))):
                    del self.bank[sym]

    def _calibrate_symbol(self, sym: str, variants: list[dict[str, Any]]):
        """Per-symbol consensus statistics and per-variant calibrated anchor / pressure compensation."""
        cls = classify_symbol(sym)
        hs = sorted(v["_ink"]["ink_h"] for v in variants)
        ws = sorted(v["_ink"]["ink_w"] for v in variants)
        cons_dip = _consensus_dip(sym, cls, variants)
        self._sym_stats[sym] = {
            "cls": cls,
            "med_h": hs[len(hs) // 2],
            "med_w": ws[len(ws) // 2],
            "cons_dip": cons_dip,
        }
        for v in variants:
            v["_anchor_y"] = _calibrated_anchor_y(sym, cls, cons_dip, v)
            v["_p_scale"] = self._pressure_scale(v["_ink"]["med_p"])

    def _pressure_scale(self, med_p: float) -> float:
        """Pressure compensation of one variant relative to the card's global median pressure."""
        return min(1.22, max(0.80, self.global_med_pressure / max(0.45, med_p)))

    @staticmethod
    def _plausible_shape(lbl: str, rec: dict[str, Any]) -> bool:
        """Reject VLM label noise using cheap geometric priors (aspect ratio)."""
        w = max(0.5, float(rec.get("w", 1.0)))
        h = max(0.5, float(rec.get("h", 1.0)))
        if lbl in ("-", "−"):
            return w >= 2.2 * h
        if lbl == "=":
            return w >= 1.3 * h and len(rec.get("strokes", [])) <= 2 or w >= 1.6 * h
        if lbl in ("(", ")", "[", "]", "|", "{", "}"):
            return h >= 1.7 * w
        if lbl in ("∫",):
            return h >= 1.8 * w
        if lbl in (".", ",", "·"):
            return max(w, h) <= 8.0
        return True

    def _breed_child_variant(self, pool: list[dict[str, Any]]) -> dict[str, Any] | None:
        """
        Genetic / Geodesic Handwriting Crossover:
        Breeds a brand-new child glyph on the user's real handwriting manifold from 2-3
        same-topology, direction-compatible parent variants via arc-length convex blending
        + per-stroke weight crossover!
        """
        if len(pool) < 2:
            return None
        p0 = self.rng.choice(pool)
        k_strokes = len(p0.get("strokes", []))
        if k_strokes == 0 or k_strokes > 4:
            return None
        parents = self._pick_breeding_parents(p0, pool, k_strokes)
        if parents is None:
            return None
        normalized = self._normalize_parent_strokes(parents)
        if normalized is None:
            return None
        norm_parents, ref_yb = normalized
        if not _parents_compatible(norm_parents, k_strokes, p0):
            return None
        child_strokes, child_bb = self._blend_parent_strokes(norm_parents, p0, k_strokes)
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
        child_rec["_p_scale"] = self._pressure_scale(cm["med_p"])
        return child_rec

    def _pick_breeding_parents(self, p0: dict[str, Any], pool: list[dict[str, Any]], k_strokes: int) -> list[dict[str, Any]] | None:
        """p0 plus 1-2 same-stroke-count mates of similar aspect ratio, or None if no mate exists."""
        w0 = max(1.0, float(p0.get("w", 10.0)))
        h0 = max(1.0, float(p0.get("h", 10.0)))
        ar0 = w0 / h0
        mates = [
            v
            for v in pool
            if v is not p0
            and len(v.get("strokes", [])) == k_strokes
            and 0.68 <= (max(1.0, float(v.get("w", 10.0))) / max(1.0, float(v.get("h", 10.0)))) / ar0 <= 1.48
        ]
        if not mates:
            return None
        n_mates = min(2 if len(mates) >= 2 and self.rng.random() < 0.45 else 1, len(mates))
        return [p0] + self.rng.sample(mates, n_mates)

    def _normalize_parent_strokes(self, parents: list[dict[str, Any]]) -> tuple[list[list[list[tuple[float, float, float]]]], float] | None:
        """
        Resamples each parent's strokes into the primary parent's calibrated (ink_mx, anchor_y, ink_h) frame,
        strokes sorted canonically by (y_mid, x_mid) so '=' and ':' never cross-blend.
        Returns (normalized parents, reference anchor y), or None if a stroke cannot be sampled.
        """
        p0 = parents[0]
        m0 = p0.get("_ink") or self._variant_ink_metrics(p0)
        ref_h = max(3.0, float(m0["ink_h"]))
        ref_yb = float(p0.get("_anchor_y", m0["p97_y"]))
        ref_mx = 0.5 * (m0["ink_x0"] + m0["ink_x1"])

        norm_parents: list[list[list[tuple[float, float, float]]]] = []
        for pv in parents:
            mp = pv.get("_ink") or self._variant_ink_metrics(pv)
            ph = max(3.0, float(mp["ink_h"]))
            pyb = float(pv.get("_anchor_y", mp["p97_y"]))
            pmx = 0.5 * (mp["ink_x0"] + mp["ink_x1"])
            sc_n = ref_h / ph
            p_st_pts = []
            for st in pv["strokes"]:
                pts = sample_bezier_stroke_arclen(st, n_samples=16)
                if pts is None:
                    return None
                p_st_pts.append([(ref_mx + (x - pmx) * sc_n, ref_yb + (y - pyb) * sc_n, w) for x, y, w in pts])
            norm_parents.append(p_st_pts)

        for strokes in norm_parents:
            strokes.sort(key=lambda pts: (sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts)))
        return norm_parents, ref_yb

    def _blend_parent_strokes(
        self, norm_parents: list[list[list[tuple[float, float, float]]]], p0: dict[str, Any], k_strokes: int
    ) -> tuple[list[dict[str, Any]], list[float]]:
        """Dirichlet-weighted convex blend of normalized parents, stroke by stroke, into Bezier strokes."""
        n_parents = len(norm_parents)
        base_raw = [self.rng.uniform(0.25, 1.0) for _ in norm_parents]
        child_strokes: list[dict[str, Any]] = []
        all_xs: list[float] = []
        all_ys: list[float] = []
        for si in range(k_strokes):
            raw_w = [max(0.15, w * self.rng.uniform(0.75, 1.25)) for w in base_raw]
            sw = sum(raw_w)
            lam = [w / sw for w in raw_w]
            blended_pts = []
            for ui in range(16):
                bx = sum(lam[pi] * norm_parents[pi][si][ui][0] for pi in range(n_parents))
                by = sum(lam[pi] * norm_parents[pi][si][ui][1] for pi in range(n_parents))
                bw = sum(lam[pi] * norm_parents[pi][si][ui][2] for pi in range(n_parents))
                blended_pts.append((bx, by, bw))
                all_xs.append(bx)
                all_ys.append(by)
            child_strokes.append(_pts_to_catmull_bezier_stroke(blended_pts, dur_ms=int(p0["strokes"][si].get("dur_ms", 160))))
        child_bb = [min(all_xs), min(all_ys), max(all_xs), max(all_ys)]
        return child_strokes, child_bb

    def _wild_pool(self, kn: engine_knobs.Knobs) -> dict[str, list[dict[str, Any]]]:
        """Wild variants per key, calibrated like card variants (ink metrics, anchor, pressure) with the card's
        per-symbol consensus, so a wild glyph is scaled and anchored by exactly the same rules."""
        filt = kn.variant_filter == "on" and self._card_path is not None
        ck = (kn.wild_card, kn.wild_min, kn.wild_top, filt and variant_filter.params(kn))
        if self._wild_key != ck:
            syms = wild_bank.load_symbols(kn.wild_card)
            if filt:  # before select_pool: a symbol whose filtered pool falls under wild_min is not drawn wild
                ex, _ = variant_filter.wild_decision(self._card_path, wild_bank.resolve(kn.wild_card), kn)
                syms = {k: [v for v in vs if v["id"] not in ex] for k, vs in syms.items()}
            raw = wild_bank.select_pool(syms, kn.wild_min, kn.wild_top)
            pool: dict[str, list[dict[str, Any]]] = {}
            for key, vs in raw.items():
                stat = self._sym_stats.get(key)
                if stat is None:
                    continue
                cal = []
                for v0 in vs:
                    v = dict(v0)
                    v["_ink"] = self._variant_ink_metrics(v)
                    v["_anchor_y"] = _calibrated_anchor_y(key, stat["cls"], stat["cons_dip"], v)
                    v["_p_scale"] = self._pressure_scale(v["_ink"]["med_p"])
                    cal.append(v)
                pool[key] = cal
            self._wild, self._wild_key = pool, ck
        return self._wild

    def _pick_wild(self, key: str) -> dict[str, Any] | None:
        """With probability p_wild, one of the user's in-context wild variants of `key` (LRU like the card)."""
        kn = engine_knobs.current()
        p_wild = kn.p_wild * (kn.text_wild if self.text_run else 1.0)
        if kn.p_wild <= 0.0:
            return None
        pool = self._wild_pool(kn).get(key)
        # the draw comes first so the random stream stays aligned across wild_ctx settings (paired comparisons)
        if not pool or self.rng.random() >= p_wild or (self.wild_block and kn.wild_ctx == "base"):
            return None
        recent = self._recent_ids.get(key, [])
        chosen = self.rng.choice([v for v in pool if v["id"] not in recent] or pool)
        self._recent_ids[key] = (recent + [chosen["id"]])[-5:]
        return chosen

    def pick_size_matched(self, key: str, target_h: float, fs: float | None = None) -> dict[str, Any] | None:
        """`target_h` is in page pt; `fs` (the glyph's font size) lets knob size_match_fix="units" compare it in
        card units (target_h / sc_global)."""
        variants = self.drawable(key)
        if not variants:
            return None
        wild = self._pick_wild(key)
        if wild is not None:
            return wild
        if len(variants) == 1:
            return variants[0]
        # 5-step LRU history so repeated symbols (\mu, \Phi, g, i) cycle smoothly without cloning!
        recent = self._recent_ids.get(key, [])
        pool = [v for v in variants if v.get("id") not in recent] or [v for v in variants if v.get("id") != (recent[-1] if recent else None)] or variants
        top_k = self._size_preferred(pool, target_h, fs)

        # 65% of the time, breed a brand-new child variant from 2-3 compatible real parents!
        if len(top_k) >= 2 and self.rng.random() < 0.65:
            child = self._breed_child_variant(top_k)
            if child is not None:
                return child

        chosen = self.rng.choice(top_k)
        cid = chosen.get("id", "")
        recent.append(cid)
        if len(recent) > min(5, len(variants) - 1):
            recent = recent[-min(5, len(variants) - 1) :]
        self._recent_ids[key] = recent
        return chosen

    def drawable(self, key: str) -> list[dict[str, Any]] | None:
        """The card variants of `key` the engine may draw: all of them, or (knob variant_filter="on") those the
        variant filter does not exclude as reading like another symbol."""
        variants = self.bank.get(key)
        kn = engine_knobs.current()
        if not variants or kn.variant_filter == "off" or self._card_path is None:
            return variants
        ex, _ = variant_filter.card_decision(self._card_path, kn)
        return [v for v in variants if v.get("id") not in ex] or variants

    def _size_preferred(self, pool: list[dict[str, Any]], target_h: float, fs: float | None) -> list[dict[str, Any]]:
        """Candidate variants (also the breeding parents): the 6 closest to the target height, or the whole pool
        for size_match_fix="uniform" (the card is drawn at one size, so its heights carry no size information)."""
        mode = engine_knobs.current().size_match_fix
        if mode == "uniform":
            return list(pool)
        if mode == "units" and fs:
            target_h = target_h * self.x_height_guide / (0.56 * fs)  # page pt -> card units (/ sc_global)
        pool_sorted = sorted(pool, key=lambda v: abs(float(v.get("h", target_h)) - target_h))
        return pool_sorted[: min(6, len(pool_sorted))]

    def make_glyph_placer(
        self,
        base_width: float = 0.56,
        scale_clamp: tuple[float, float] = (0.14, 1.45),
        page_idx: int = 0,
    ):
        """
        Penmark-grade typographic glyph placer:
        Uses calibrated x-height / cap-height / descender / math-axis anchors and
        non-repeating curated lossless Apple Pencil cubic-Bezier variants.
        """

        def _placer(sym: str, gx: float, g_base_y: float, fs: float, adv: float, ymax: float, ymin: float, line_slope: float):
            cell = _GlyphCell(gx, g_base_y, fs, adv, ymax, ymin, line_slope, base_width, scale_clamp, page_idx)
            return self._place_glyph(sym, cell)

        return _placer

    def _place_glyph(self, sym: str, cell: _GlyphCell) -> tuple[list[dict[str, Any]], tuple[float, float, float, float]]:
        """Strokes and ink bbox for one symbol: native drawing, else a bank variant, else a placeholder."""
        key = SYMBOL_NAME_MAP.get(sym, sym)
        drawn = self._draw_symbol(key, cell)
        if drawn is not None:
            return drawn
        key = self._resolve_bank_key(key)
        target_h = _target_height(key, cell.fs)
        chosen = self.pick_size_matched(key, target_h, cell.fs)
        if chosen is None and key == "}" and "{" in self.bank:
            chosen = self._mirror_brace(target_h, cell.fs)
        if chosen is None:
            return self._draw_unmatched_glyph(key, cell)
        return self._render_variant(key, chosen, cell)

    def _draw_symbol(self, key: str, cell: _GlyphCell):
        """Dispatch to a native drawer: compound fallbacks only for keys absent from the bank."""
        if key not in self.bank:
            handler = _MISSING_GLYPH_DRAWERS.get(key)
            if handler is not None:
                drawn = handler(self, key, cell)
                if drawn is not None:
                    return drawn
        handler = _ALWAYS_GLYPH_DRAWERS.get(key)
        return None if handler is None else handler(self, key, cell)

    def _resolve_bank_key(self, key: str) -> str:
        """Map a TeX-derived key onto the bank key actually stored on the card."""
        if key == "ℒ" and "L" in self.bank:
            return "L"
        if key in self.bank:
            return key
        if key.lower() in self.bank:
            return key.lower()
        if key.upper() in self.bank:
            return key.upper()
        if tex_char(key) in self.bank:  # \angle -> ∠ (practice sheets store the written character)
            return tex_char(key)
        return key

    def _mirror_brace(self, target_h: float, fs: float | None = None) -> dict[str, Any] | None:
        """Synthesize `}` by horizontally mirroring a bank `{` variant."""
        src = self.pick_size_matched("{", target_h, fs)
        if src is None:
            return None
        x0, _, x1, _ = src["bb"]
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
        return {**src, "strokes": mir_strokes}

    def _draw_unmatched_glyph(self, key: str, c: _GlyphCell):
        """Micro-strokes for tiny punctuation and a few Greek letters the card lacks; else a logged placeholder dash."""
        pen = c.pen_width(0.76)
        gx, g_base_y, fs, adv = c.gx, c.g_base_y, c.fs, c.adv
        if key == "'":
            px = gx + 0.35 * adv
            py = g_base_y - 0.78 * fs
            pts = [(px + 0.8, py, 1.05), (px + 0.1, py + 2.4, 1.15), (px - 0.8, py + 4.8, 0.75)]
            return [c.stroke(pts, pen)], (px - 1.0, py, px + 1.0, py + 5.0)
        if key == ",":
            px = gx + 0.40 * adv
            py = g_base_y - 1.2
            pts = [(px + 0.5, py, 1.10), (px + 0.1, py + 2.2, 1.15), (px - 1.1, py + 4.4, 0.70)]
            return [c.stroke(pts, pen)], (px - 1.2, py, px + 0.8, py + 4.6)
        if key in (".", "·"):
            px = gx + 0.45 * adv
            py = g_base_y - (0.35 * fs if key == "·" else 1.5)
            pts = [(px - 0.6, py, 1.15), (px + 0.6, py + 0.5, 1.20), (px, py - 0.4, 0.90)]
            return [c.stroke(pts, pen)], (px - 1.0, py - 1.0, px + 1.0, py + 1.0)
        if key == "ρ":
            cx, cy = gx + 0.5 * adv, g_base_y - 0.30 * fs
            r = fs * 0.24
            pts = [(cx - r, g_base_y + 0.28 * fs, 0.90), (cx - r * 0.7, cy, 1.10)] + [
                (cx + r * math.cos(a), cy + r * math.sin(a), 1.05) for a in (3.14, 4.2, 5.3, 6.28, 1.1, 2.2, 3.0)
            ]
            return [c.stroke(pts, pen)], (cx - r - 1, cy - r - 1, cx + r + 1, g_base_y + 0.28 * fs)
        if key == "η":
            x0, yb, yt = gx + 1.5, g_base_y, g_base_y - 0.52 * fs
            w = max(5.5, fs * 0.44)
            pts = [
                (x0, yt + 1.0, 0.95),
                (x0 + 0.5, yb, 1.10),
                (x0 + 0.8, yt + 1.5, 0.95),
                (x0 + w * 0.55, yt, 1.05),
                (x0 + w, yt + 1.5, 1.05),
                (x0 + w * 0.85, yb + 0.30 * fs, 0.85),
            ]
            return [c.stroke(pts, pen)], (x0 - 1, yt - 1, x0 + w + 1, yb + 0.30 * fs)
        if key == "ψ":
            cx, yb, yt = gx + 0.5 * adv, g_base_y, g_base_y - 0.62 * fs
            w = max(6.0, fs * 0.46)
            cup = [
                (cx - w * 0.5, yt + 1.5, 0.95),
                (cx - w * 0.35, yb - 0.5, 1.10),
                (cx, yb, 1.12),
                (cx + w * 0.35, yb - 0.5, 1.05),
                (cx + w * 0.5, yt + 1.5, 0.90),
            ]
            stem = [(cx, yt - 1.5, 0.95), (cx - 0.3, yb + 0.28 * fs, 1.05)]
            return [c.stroke(cup, pen), c.stroke(stem, pen)], (cx - w * 0.5 - 1, yt - 1.5, cx + w * 0.5 + 1, yb + 0.28 * fs)
        # No card glyph and no native handler: draw a placeholder dash and record it.
        self.missing[key] += 1
        x0 = gx + 1.0
        x1 = gx + max(3.5, adv * 0.65)
        ym = g_base_y - fs * 0.35
        pts = [(x0, ym, 0.85), (0.5 * (x0 + x1), ym, 1.05), (x1, ym, 0.80)]
        return [c.stroke(pts, pen)], (x0, ym - 2.0, x1, ym + 2.0)

    def _render_variant(self, key: str, chosen: dict[str, Any], c: _GlyphCell):
        """Scale, place and rotate a bank variant with calibrated anchors and wrist-motion jitter."""
        # Soft-spring normalization + true ink anchor: tolerant of oversized/undersized template cells
        # while keeping authentic personal proportions.
        m = chosen.get("_ink") or self._variant_ink_metrics(chosen)
        src_w = max(1.2, float(m["ink_w"]))
        src_h = max(1.2, float(m["ink_h"]))
        src_mx = 0.5 * (m["ink_x0"] + m["ink_x1"])
        src_my = float(chosen.get("_anchor_y", m["p97_y"]))
        stat = self._sym_stats.get(key)
        cls = stat["cls"] if stat else classify_symbol(key)
        sym_med_h = float(stat["med_h"]) if stat else src_h
        sym_med_w = float(stat["med_w"]) if stat else src_w
        xh_guide = max(4.0, float(chosen.get("x_height_guide", self.x_height_guide)))
        kn = engine_knobs.current()
        x_h_target = c.fs * kn.xh_frac
        # Damped intra-symbol variant variation: preserves natural ±5% human nuance, kills 1.5x outliers!
        damped_var = min(1.0 + kn.damp_clip, max(1.0 - kn.damp_clip, 1.0 + kn.damp_gain * (src_h / max(1.0, sym_med_h) - 1.0)))
        micro_var = self._advance_motor()
        fit = _GlyphFit(
            ink=m,
            src_w=src_w,
            src_h=src_h,
            src_my=src_my,
            cls=cls,
            sym_med_h=sym_med_h,
            sym_med_w=sym_med_w,
            xh_guide=xh_guide,
            x_h_target=x_h_target,
            sc_global=x_h_target / xh_guide,
            damped_var=damped_var,
        )
        sc, src_my, dst_my = self._scale_for_glyph(key, fit, c, micro_var)
        # descender knob: lengthen only the part below the baseline anchor (g, y, p, ligatures that dip, f, Q, J)
        below = kn.desc_stretch if stat and stat["cons_dip"] > 0.05 and (kn.desc_scope == "all" or any(ch in DESCENDERS for ch in key)) else 1.0

        dst_mx = c.gx + 0.48 * c.adv
        # Biomechanical AR(1) rotation, shear, and aspect (smooth wrist inertia instead of IID noise!)
        rot = c.line_slope + self._motor_rot + self.rng.uniform(-0.004, 0.004)
        if kn.jit_ls or kn.jit_rot or kn.jit_dy:
            gain = (kn.text_jit if self.text_run else 1.0) * (kn.jit_twins if key in SIZE_TWINS else 1.0)
            sc, rot, dst_my = self._rigid_jitter(kn, sc, rot, dst_my, c.fs, gain)
        shear_x = self._motor_shear + self.rng.uniform(-0.008, 0.008)
        if self.text_run and kn.text_deslant_deg:
            shear_x += math.tan(math.radians(kn.text_deslant_deg))
        if kn.deslant:
            shear_x += kn.deslant * max(0.0, self._symbol_lean(key) - math.tan(math.radians(kn.slant_target_deg)))
        aspect_x = self._motor_aspect * self.rng.uniform(0.99, 1.01)
        # Gently narrow ':' so horizontal dash-like template dots read unmistakably as a colon (not '=')!
        if key == ":":
            aspect_x *= 0.52
        # Constant-Nib Physics with gentle pressure lightening on small subscripts (prevents ink blotching!)
        p_scale = float(chosen.get("_p_scale", 1.0))
        nib_scale = min(1.04, max(0.72, (c.fs / 13.5) ** 0.42))
        stroke_w = c.base_width * nib_scale * p_scale
        out = self._transform_variant_strokes(chosen, src_mx, src_my, dst_mx, dst_my, sc, rot, shear_x, aspect_x, stroke_w, c, below)
        if key in HBAR_GLYPHS and kn.hbar("glyphs"):
            return self._hand_drawn_bars(*out, kn.hbar_amp, key=key)
        return out

    def _hand_drawn_bars(self, sts: list[dict[str, Any]], bbox: tuple[float, float, float, float], amp: float, key: str = ""):
        """E2: redraw the glyph's straight horizontal strokes with harvested real bars (hbar_bank).

        Only clean bars are touched (x extent > 35% of the glyph, y/x < 0.25, extent/arc length > 0.85, so a
        one-stroke arrow keeps its head); with several bars (=, ≡, ⇒) the closest approach between any two
        must stay >= 0.4x the original, else amp is halved, then the card glyph is kept as is.
        Knob hbar_loose: on arrow-free bar glyphs (LOOSE_BAR_GLYPHS) a hooked or bowed bar (y/x < 0.5, extent/arc
        > 0.6) is redrawn too, so a wild '=' never pairs one clean bar with one curled one (reads as ≈ / ≃).
        """
        dense = [stroke_pts(st) for st in sts]
        gw = max(1e-3, bbox[2] - bbox[0])
        kn = engine_knobs.current()
        loose = kn.hbar_loose and key in LOOSE_BAR_GLYPHS
        yx, straight = (0.5, 0.6) if loose else (0.25, 0.85)
        bars = []
        for i, p in enumerate(dense):
            wx, wy = np.ptp(p[:, 0]), np.ptp(p[:, 1])
            arc = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            if wx > 0.35 * gw and wy < yx * wx and wx / max(arc, 1e-6) > straight:
                bars.append(i)
        if not bars:
            return sts, bbox
        orig_gap = _min_pair_gap([dense[i] for i in bars])
        ends = {i: (dense[i][int(np.argmin(dense[i][:, 0]))], dense[i][int(np.argmax(dense[i][:, 0]))]) for i in bars}
        # knob hbar_multi_dev: on = / ≡ / ⇒ every bar stays within this fraction of the bar gap of its chord (two
        # bars bowing or waving the same way read as ≈); hooks are capped separately (hbar_hook_pt)
        max_dev = kn.hbar_multi_dev * orig_gap if orig_gap is not None and kn.hbar_multi_dev > 0.0 else None
        for a in (amp, 0.5 * amp):
            new = {}
            for i in bars:
                left, right = ends[i]
                new[i] = hbar_bank.bar_points(
                    float(left[0]), float(left[1]), float(right[0]), float(right[1]), self.rng, amp=a, keep_tilt=False, max_dev=max_dev
                )
            if orig_gap is None or _min_pair_gap([np.asarray(v) for v in new.values()]) >= 0.4 * orig_gap:
                break
        else:
            return sts, bbox
        out = list(sts)
        x0, y0, x1, y1 = bbox
        for i, pts in new.items():
            st = sts[i]
            ws = [float(c[-1]) for c in st["raw_bezier"][2]]
            w_med = float(np.median(ws)) if ws else 1.1
            n = len(pts)
            wpts = [(x, y, w_med * hbar_bank.pressure_env(k / (n - 1)) / 1.10) for k, (x, y) in enumerate(pts)]
            cat = _pts_to_catmull_bezier_stroke(wpts, dur_ms=int(st.get("dur_ms", 160)))
            out[i] = {**st, "raw_bezier": (cat["ox"], cat["oy"], [tuple(sg) for sg in cat["segs"]])}
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            x0, y0, x1, y1 = min(x0, *xs), min(y0, *ys), max(x1, *xs), max(y1, *ys)
        return out, (x0, y0, x1, y1)

    def _rigid_jitter(self, kn: engine_knobs.Knobs, sc: float, rot: float, dst_my: float, fs: float, gain: float = 1.0) -> tuple[float, float, float]:
        """Per-glyph iid rigid jitter (knobs jit_*, times `gain`): log-scale, rotation about the anchor, vertical offset.
        The draws do not depend on `gain`, so the random stream stays aligned across gains (paired comparisons)."""
        sc *= math.exp(gain * kn.jit_ls * self._trunc_gauss(kn.jit_trunc))
        rot += gain * kn.jit_rot * self._trunc_gauss(kn.jit_trunc)
        dst_my += gain * kn.jit_dy * fs * self._trunc_gauss(kn.jit_trunc)
        return sc, rot, dst_my

    def _trunc_gauss(self, trunc: float) -> float:
        while True:
            z = self.rng.gauss(0.0, 1.0)
            if abs(z) <= trunc:
                return z

    def _symbol_lean(self, key: str) -> float:
        """Median card lean of a symbol (tan, + = top right): length-weighted near-vertical segments of each variant."""
        if key not in self._sym_lean:
            leans = [ln for v in self.bank.get(key, []) if (ln := _variant_lean(v)) is not None]
            leans.sort()
            self._sym_lean[key] = leans[len(leans) // 2] if leans else 0.0
        return self._sym_lean[key]

    def _advance_motor(self) -> float:
        """Advance the AR(1) wrist-inertia state one glyph; returns this glyph's micro scale variation."""
        # The clamps sit at ~4 stationary SDs of each AR(1) process (they almost never bind); the processes are
        # simply small and line-correlated. Per-glyph (iid) variance is the knob-controlled `_rigid_jitter`.
        self._motor_scale = max(0.96, min(1.04, 0.72 * self._motor_scale + 0.28 * self.rng.uniform(0.96, 1.04)))
        self._motor_rot = max(-0.014, min(0.014, 0.72 * self._motor_rot + 0.28 * self.rng.uniform(-0.015, 0.015)))
        self._motor_shear = max(-0.035, min(0.035, 0.75 * self._motor_shear + 0.25 * self.rng.uniform(-0.038, 0.038)))
        self._motor_aspect = max(0.955, min(1.045, 0.72 * self._motor_aspect + 0.28 * self.rng.uniform(0.95, 1.05)))
        return self._motor_scale * self.rng.uniform(0.988, 1.012)

    def _transform_variant_strokes(
        self,
        chosen: dict[str, Any],
        src_mx: float,
        src_my: float,
        dst_mx: float,
        dst_my: float,
        sc: float,
        rot: float,
        shear_x: float,
        aspect_x: float,
        stroke_w: float,
        c: _GlyphCell,
        below_stretch: float = 1.0,
    ):
        out_sts = []
        minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
        for st in chosen["strokes"]:
            nst, sbb = transform_raw_bezier_stroke(
                st,
                src_mx,
                src_my,
                dst_mx,
                dst_my,
                sc,
                rot,
                base_width=stroke_w,
                page_idx=c.page_idx,
                shear_x=shear_x,
                aspect_x=aspect_x,
                below_stretch=below_stretch,
            )
            if nst is not None:
                out_sts.append(nst)
                minx = min(minx, sbb[0])
                miny = min(miny, sbb[1])
                maxx = max(maxx, sbb[2])
                maxy = max(maxy, sbb[3])
        if not out_sts:
            return [], (c.gx, c.g_base_y - c.fs, c.gx + c.adv, c.g_base_y)
        return out_sts, (minx, miny, maxx, maxy)

    def _scale_for_glyph(self, key: str, fit: _GlyphFit, c: _GlyphCell, micro_var: float) -> tuple[float, float, float]:
        """Returns (scale, source anchor y, destination anchor y) for a bank variant, by symbol class."""
        ink = fit.ink
        fs, g_base_y = c.fs, c.g_base_y
        x_h_target, src_w, src_h = fit.x_h_target, fit.src_w, fit.src_h
        clamp = c.scale_clamp
        mid_y = 0.5 * (ink["ink_y0"] + ink["ink_y1"])
        if key in ("-", "−"):
            target_w = fs * 0.48 * micro_var
            return _clamp_scale(target_w / src_w, clamp), mid_y, g_base_y - _axis(fs)
        if key in ("·", "⋅"):
            target_dim = x_h_target * 0.24 * micro_var
            return _clamp_scale(target_dim / max(src_w, src_h), clamp), mid_y, g_base_y - _axis(fs)
        if key == ".":
            target_dim = x_h_target * 0.20 * micro_var
            return _clamp_scale(target_dim / max(src_w, src_h), clamp), ink["ink_y1"], g_base_y
        if key == ",":
            target_h_eff = x_h_target * 0.40 * micro_var
            return _clamp_scale(target_h_eff / src_h, clamp), ink["ink_y0"] + 0.32 * src_h, g_base_y
        if key == ":":
            target_h_eff = x_h_target * 0.80 * micro_var
            return _clamp_scale(target_h_eff / src_h, clamp), mid_y, g_base_y - 0.42 * x_h_target
        if key == ";":
            target_h_eff = x_h_target * 0.92 * micro_var
            return _clamp_scale(target_h_eff / src_h, clamp), ink["ink_y1"] - 0.24 * src_h, g_base_y
        if key in TALL_OPS:
            # Proper commanding display scale for \sum, \prod, \int!
            ideal_h = fs * (1.78 if key in ("∫", "∬", "∮") else 1.42) * engine_knobs.current().tall_op_h
            sc = _clamp_scale((ideal_h * fit.damped_var * micro_var) / src_h, clamp)
            return sc, mid_y, g_base_y - _axis(fs)
        if key in MATH_OPS:
            sc = self._math_op_scale(key, fit, c, micro_var)
            return sc, mid_y, g_base_y - _axis(fs)
        if key in BRACKETS:
            ideal_h = fs * 1.12 * engine_knobs.current().bracket_h
            sc = _clamp_scale((ideal_h * fit.damped_var * micro_var) / src_h, clamp)
            return sc, mid_y, g_base_y - _axis(fs)
        if key in PUNCT_HIGH:
            ideal_h = x_h_target * 0.44
            return _clamp_scale((ideal_h * micro_var) / src_h, clamp), mid_y, g_base_y - 0.74 * fs
        return self._letter_scale(key, fit, c, micro_var)

    def _math_op_scale(self, key: str, fit: _GlyphFit, c: _GlyphCell, micro_var: float) -> float:
        """Scale for math operators: bound both height and width so wide arrows and tall symbols match."""
        fs, clamp = c.fs, c.scale_clamp
        src_w, src_h = fit.src_w, fit.src_h
        if key in ("→", "⇒", "⇔", "="):
            target_w = fs * (0.86 if key in ("→", "⇒", "⇔") else 0.58)
            sc = _clamp_scale((target_w * micro_var) / max(src_w, fit.sym_med_w * 0.85), clamp)
            # Guard against overly tall '=' or arrows
            if src_h * sc > fs * 0.65:
                sc = (fs * 0.65) / src_h
            return sc
        if key == "∅":
            # Set symbol \emptyset should match the visual weight of set letters A, B, C (~0.78 * fs)
            ideal_h = fs * 0.78
            return _clamp_scale((ideal_h * fit.damped_var * micro_var) / src_h, clamp)
        ideal_h = fs * (
            0.58 if key in ("+", "±", "×", "≤", "≥", "≠", "≈", "≡", "∈", "∉", "⊂", "⊆", "∪", "∩", "⊗", "⊕", "⪰", "⪯", "≻", "≺", "≅", "≃", "≪", "≫") else 0.52
        )
        if key in ("+", "±"):
            ideal_h *= engine_knobs.current().plus_h
        raw_h_scaled = fit.sym_med_h * (fit.x_h_target / fit.xh_guide)
        blended_h = 0.82 * ideal_h + 0.18 * min(ideal_h * 1.25, max(ideal_h * 0.78, raw_h_scaled))
        return _clamp_scale((blended_h * fit.damped_var * micro_var) / src_h, clamp)

    def _letter_scale(self, key: str, fit: _GlyphFit, c: _GlyphCell, micro_var: float) -> tuple[float, float, float]:
        """Golden-spot normalization for letters and ligatures, anchored to the card's global x-height scale."""
        clamp = c.scale_clamp
        src_h = fit.src_h
        kn = engine_knobs.current()
        ideal_ratio = _ideal_ratio(key, fit.cls, kn.ratio_table)

        raw_ratio = fit.sym_med_h / fit.xh_guide
        # Gentle spring (0.48) preserves natural personal scale while taming extreme outliers!
        spring = kn.letter_spring
        clamped_raw = min(ideal_ratio * kn.letter_clamp[1], max(ideal_ratio * kn.letter_clamp[0], raw_ratio))
        eff_ratio = (1.0 - spring) * clamped_raw + spring * ideal_ratio
        if self.text_run and kn.text_spring:
            # prose: pull the card's per-letter height ratios (a/e/o ~30% under c/s/x on the card) toward one x-height
            text_ideal = _ideal_ratio(key, fit.cls, kn.text_ratio_table) if kn.text_ratio_table else ideal_ratio
            eff_ratio = (1.0 - kn.text_spring) * eff_ratio + kn.text_spring * text_ideal
        sc_raw = (fit.x_h_target * eff_ratio * fit.damped_var * micro_var) / src_h

        # Safety band around sc_global so ligatures (es, ing) never shrink 40% & a/e never bloat 1.4x!
        band = kn.lig_band if len(key) >= 2 else kn.letter_band
        sc_lo, sc_hi = fit.sc_global * band[0], fit.sc_global * band[1]
        sc = _clamp_scale(min(max(sc_raw, sc_lo), sc_hi), clamp)

        # Typographic optical overshoot (+2.5% x-height) for round-bottom letters so curved bottoms
        # align dead-level with flat bottoms on the baseline!
        overshoot = (0.025 * fit.x_h_target) if (len(key) == 1 and key in ROUND_BOTTOM_CHARS) else 0.0
        dst_my = c.g_base_y + overshoot + self.rng.uniform(-0.08, 0.08)
        return sc, fit.src_my, dst_my

    # ---- Native drawers: compound fallbacks (used only when the card lacks the key) ----

    def _draw_double_bar(self, key: str, c: _GlyphCell):
        """‖ as two adjacent card '|' glyphs."""
        if "|" not in self.bank:
            return None
        s1, b1 = self._place_glyph("|", replace(c, gx=c.gx - 1.2, adv=c.adv * 0.55))
        s2, b2 = self._place_glyph("|", replace(c, gx=c.gx + 2.2, adv=c.adv * 0.55))
        return s1 + s2, _merge_bbox(b1, b2)

    def _draw_double_integral(self, key: str, c: _GlyphCell):
        """∬ as two offset card '∫' glyphs."""
        if "∫" not in self.bank:
            return None
        s1, b1 = self._place_glyph("∫", replace(c, gx=c.gx - 2.0, adv=c.adv * 0.55))
        s2, b2 = self._place_glyph("∫", replace(c, gx=c.gx + 4.5, adv=c.adv * 0.55))
        return s1 + s2, _merge_bbox(b1, b2)

    def _draw_contour_integral(self, key: str, c: _GlyphCell):
        """∮ as a card '∫' with a hand-drawn over-closed ring."""
        if "∫" not in self.bank:
            return None
        fs = c.fs
        s1, b1 = self._place_glyph("∫", c)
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
        s1.append(c.stroke(ring, c.pen_width(0.74) * 0.95))
        return s1, (min(b1[0], cx - rx - 0.8), b1[1], max(b1[2], cx + rx + 0.8), b1[3])

    def _draw_hbar(self, key: str, c: _GlyphCell):
        """ħ as a card 'h' with a crossbar."""
        if "h" not in self.bank:
            return None
        s1, b1 = self._place_glyph("h", c)
        bar_y = b1[1] + 0.28 * (b1[3] - b1[1])
        bar = [(b1[0] - 1.0, bar_y + 1.0, 0.9), (b1[0] + 0.65 * (b1[2] - b1[0]), bar_y - 1.0, 1.0)]
        s1.append(c.stroke(bar, c.pen_width(0.74) * 0.9))
        return s1, (min(b1[0], b1[0] - 1.0), b1[1], b1[2], b1[3])

    def _draw_prod(self, key: str, c: _GlyphCell):
        """∏ (\\prod) drawn as a top bar with two legs."""
        pen = c.pen_width(0.74)
        gx, g_base_y, fs = c.gx, c.g_base_y, c.fs
        x0, x1 = gx + 1.5, gx + max(9.5, fs * 0.72)
        yt, yb = g_base_y - 0.85 * fs, g_base_y + 0.10 * fs
        top = [(x0 - 1.0, yt, 0.95), (0.5 * (x0 + x1), yt, 1.05), (x1 + 1.0, yt, 0.95)]
        l_leg = [(x0 + 1.5, yt, 1.0), (x0 + 1.5, yb, 1.05)]
        r_leg = [(x1 - 1.5, yt, 1.0), (x1 - 1.5, yb, 1.05)]
        return [c.stroke(top, pen), c.stroke(l_leg, pen), c.stroke(r_leg, pen)], (x0 - 1.0, yt - 1.0, x1 + 1.0, yb + 1.0)

    def _draw_dagger(self, key: str, c: _GlyphCell):
        pen = c.pen_width(0.74)
        fs = c.fs
        cx = c.gx + 0.45 * c.adv
        yt, yb = c.g_base_y - 0.80 * fs, c.g_base_y + 0.05 * fs
        ym = yt + 0.32 * (yb - yt)
        w = max(4.5, fs * 0.34)
        return [
            c.stroke([(cx, yt, 0.95), (cx, yb, 1.05)], pen * 0.9),
            c.stroke([(cx - w * 0.5, ym, 0.9), (cx + w * 0.5, ym, 0.95)], pen * 0.9),
        ], (cx - w * 0.5, yt, cx + w * 0.5, yb)

    def _draw_wedge(self, key: str, c: _GlyphCell):
        """∧ (\\wedge)."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx = c.gx + 0.5 * c.adv
        yt, yb = c.g_base_y - 0.58 * fs, c.g_base_y - 0.08 * fs
        w = max(5.5, fs * 0.42)
        return [
            c.stroke([(cx - w * 0.5, yb, 0.95), (cx, yt, 1.05)], pen),
            c.stroke([(cx, yt, 1.05), (cx + w * 0.5, yb, 0.95)], pen),
        ], (cx - w * 0.5, yt, cx + w * 0.5, yb)

    def _draw_smile(self, key: str, c: _GlyphCell):
        """⌣ (\\smile, cup product)."""
        fs = c.fs
        cx = c.gx + 0.5 * c.adv
        yt, yb = c.g_base_y - 0.48 * fs, c.g_base_y - 0.14 * fs
        w = max(6.0, fs * 0.48)
        pts = [(cx - w * 0.5, yt, 0.9), (cx - w * 0.25, yb, 1.05), (cx, yb + 0.6, 1.1), (cx + w * 0.25, yb, 1.05), (cx + w * 0.5, yt, 0.9)]
        return [c.stroke(pts, c.pen_width(0.74))], (cx - w * 0.5, yt, cx + w * 0.5, yb + 1.0)

    def _draw_dots(self, key: str, c: _GlyphCell):
        """… (baseline) and ⋯ (centered) ellipsis."""
        pen = c.pen_width(0.74)
        fs = c.fs
        ym = c.g_base_y - (_axis(fs) if key == "⋯" else 0.08 * fs)
        x0 = c.gx + 1.0
        d = max(3.5, fs * 0.28)
        sts = [c.stroke([(x0 + k * d - 0.4, ym, 1.1), (x0 + k * d + 0.4, ym + 0.3, 1.1)], pen) for k in range(3)]
        return sts, (x0 - 0.6, ym - 1.0, x0 + 2 * d + 0.6, ym + 1.0)

    def _draw_ddots(self, key: str, c: _GlyphCell):
        """⋱ (\\ddots)."""
        pen = c.pen_width(0.74)
        fs = c.fs
        x0, y0 = c.gx + 1.0, c.g_base_y - 0.68 * fs
        dx, dy = max(3.5, fs * 0.28), max(2.8, fs * 0.24)
        sts = [c.stroke([(x0 + k * dx - 0.4, y0 + k * dy, 1.1), (x0 + k * dx + 0.4, y0 + k * dy + 0.3, 1.1)], pen) for k in range(3)]
        return sts, (x0 - 0.6, y0 - 1.0, x0 + 2 * dx + 0.6, y0 + 2 * dy + 1.0)

    def _draw_vdots(self, key: str, c: _GlyphCell):
        """⋮ (\\vdots)."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, y0 = c.gx + 0.45 * c.adv, c.g_base_y - 0.78 * fs
        dy = max(3.2, fs * 0.28)
        sts = [c.stroke([(cx - 0.4, y0 + k * dy, 1.1), (cx + 0.4, y0 + k * dy + 0.3, 1.1)], pen) for k in range(3)]
        return sts, (cx - 0.8, y0 - 1.0, cx + 0.8, y0 + 2 * dy + 1.0)

    def _draw_capital_pi(self, key: str, c: _GlyphCell):
        """Uppercase Π (\\Pi)."""
        pen = c.pen_width(0.74)
        gx, g_base_y, fs = c.gx, c.g_base_y, c.fs
        x0, x1 = gx + 1.2, gx + max(8.5, fs * 0.64)
        yt, yb = g_base_y - 0.78 * fs, g_base_y
        return [
            c.stroke([(x0 - 0.6, yt, 0.92), (0.5 * (x0 + x1), yt - 0.3, 1.04), (x1 + 0.6, yt, 0.92)], pen),
            c.stroke([(x0 + 1.2, yt, 1.0), (x0 + 1.0, yb, 1.04)], pen),
            c.stroke([(x1 - 1.2, yt, 1.0), (x1 - 1.0, yb, 1.04)], pen),
        ], (x0 - 0.8, yt - 0.8, x1 + 0.8, yb + 0.5)

    def _draw_theta(self, key: str, c: _GlyphCell):
        """Uppercase Θ (\\Theta): oval with a crossbar."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - 0.40 * fs
        rx, ry = max(3.8, fs * 0.30), max(4.8, fs * 0.38)
        oval = [(cx + rx * math.cos(2 * math.pi * k / 14), cy + ry * math.sin(2 * math.pi * k / 14), 0.98) for k in range(15)]
        bar = [(cx - rx * 0.62, cy, 0.95), (cx + rx * 0.62, cy, 0.95)]
        return [c.stroke(oval, pen), c.stroke(bar, pen * 0.92)], (cx - rx, cy - ry, cx + rx, cy + ry)

    def _draw_weierstrass(self, key: str, c: _GlyphCell):
        """℘ (\\wp)."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - 0.32 * fs
        r = max(3.2, fs * 0.25)
        pts = [
            (cx - r * 1.1, cy - r * 0.6, 0.85),
            (cx - r * 0.6, cy - r * 1.1, 1.0),
            (cx - r * 0.3, cy + r * 1.3, 1.08),
            (cx - r * 0.2, cy - r * 0.2, 1.0),
            (cx + r * 0.6, cy - r * 0.8, 1.02),
            (cx + r * 1.0, cy, 1.05),
            (cx + r * 0.4, cy + r * 0.7, 0.98),
            (cx - r * 0.2, cy + r * 0.5, 0.85),
        ]
        return [c.stroke(pts, pen)], (cx - r * 1.2, cy - r * 1.2, cx + r * 1.1, cy + r * 1.4)

    def _draw_circled_op(self, key: str, c: _GlyphCell):
        """⊗ (\\otimes) and ⊕ (\\oplus): ring with a cross or plus."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - _axis(fs)
        r = max(4.0, fs * 0.30)
        ring = [(cx + r * math.cos(2 * math.pi * k / 14), cy + r * math.sin(2 * math.pi * k / 14), 0.96) for k in range(15)]
        if key == "⊗":
            d = r * 0.70
            s1 = [(cx - d, cy - d, 0.95), (cx + d, cy + d, 0.95)]
            s2 = [(cx + d, cy - d, 0.95), (cx - d, cy + d, 0.95)]
        else:
            s1 = [(cx - r * 0.85, cy, 0.95), (cx + r * 0.85, cy, 0.95)]
            s2 = [(cx, cy - r * 0.85, 0.95), (cx, cy + r * 0.85, 0.95)]
        return [c.stroke(ring, pen * 0.92), c.stroke(s1, pen * 0.9), c.stroke(s2, pen * 0.9)], (cx - r, cy - r, cx + r, cy + r)

    def _draw_ll_gg(self, key: str, c: _GlyphCell):
        """≪ (\\ll) and ≫ (\\gg): two stacked chevrons."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - _axis(fs)
        w, h = max(4.2, fs * 0.32), max(3.6, fs * 0.28)
        sgn = -1.0 if key == "≪" else 1.0
        sts = []
        for off in (-2.2, 2.2):
            sts.append(c.stroke([(cx + off - sgn * w * 0.5, cy - h, 0.92), (cx + off + sgn * w * 0.5, cy, 1.05)], pen))
            sts.append(c.stroke([(cx + off + sgn * w * 0.5, cy, 1.05), (cx + off - sgn * w * 0.5, cy + h, 0.92)], pen))
        return sts, (cx - 2.2 - w * 0.5, cy - h, cx + 2.2 + w * 0.5, cy + h)

    def _draw_succ_prec(self, key: str, c: _GlyphCell):
        """\\succ, \\prec, \\succeq, \\preceq: composed from card ≻/≺ and '-' when available, else drawn."""
        pen = c.pen_width(0.74)
        gx, g_base_y, fs, adv = c.gx, c.g_base_y, c.fs, c.adv
        base_op = "≻" if key == "⪰" else ("≺" if key == "⪯" else "")
        if base_op and base_op in self.bank:
            s_op, b_op = self._place_glyph(base_op, replace(c, g_base_y=g_base_y - 0.08 * fs, fs=fs * 0.92))
            bar_y = b_op[3] + 2.2
            if "-" in self.bank:
                s_bar, b_bar = self._place_glyph("-", replace(c, g_base_y=bar_y + _axis(fs) * 0.78, fs=fs * 0.78))
                # Center bar horizontally under base_op
                dx_b = 0.5 * (b_op[0] + b_op[2]) - 0.5 * (b_bar[0] + b_bar[2])
                s_bar = [shift_stroke_xy(st, dx_b, 0.0) for st in s_bar]
                return s_op + s_bar, (min(b_op[0], b_bar[0] + dx_b), b_op[1], max(b_op[2], b_bar[2] + dx_b), max(b_op[3], b_bar[3]))
            s_op.append(c.stroke([(b_op[0], bar_y, 1.15), (b_op[2], bar_y, 1.18)], pen))
            return s_op, (b_op[0], b_op[1], b_op[2], bar_y + 0.8)
        cx, cy = gx + 0.5 * adv, g_base_y - 0.36 * fs
        w, h = max(5.2, fs * 0.40), max(3.4, fs * 0.26)
        sgn = 1.0 if key in ("≻", "⪰") else -1.0
        c_top = [(cx - sgn * w * 0.5, cy - h, 1.12), (cx + sgn * w * 0.1, cy - h * 0.25, 1.25), (cx + sgn * w * 0.5, cy, 1.32)]
        c_bot = [(cx + sgn * w * 0.5, cy, 1.32), (cx + sgn * w * 0.1, cy + h * 0.25, 1.25), (cx - sgn * w * 0.5, cy + h, 1.12)]
        sts = [c.stroke(c_top, pen), c.stroke(c_bot, pen)]
        yb = cy + h
        if key in ("⪰", "⪯"):
            yb = cy + h + 2.6
            sts.append(c.stroke([(cx - w * 0.5, yb, 1.18), (cx + w * 0.5, yb, 1.18)], pen))
        return sts, (cx - w * 0.5, cy - h, cx + w * 0.5, yb + 0.5)

    def _draw_setminus(self, key: str, c: _GlyphCell):
        """∖ (\\setminus)."""
        pen = c.pen_width(0.74)
        fs = c.fs
        x0, x1 = c.gx + 1.5, c.gx + max(5.5, fs * 0.42)
        yt, yb = c.g_base_y - 0.72 * fs, c.g_base_y + 0.08 * fs
        return [c.stroke([(x0, yt, 0.92), (0.5 * (x0 + x1), 0.5 * (yt + yb), 1.04), (x1, yb, 0.92)], pen)], (x0, yt, x1, yb)

    def _draw_iff(self, key: str, c: _GlyphCell):
        """⇔ (\\iff): double bar with two arrowheads."""
        pen = c.pen_width(0.74)
        gx, fs = c.gx, c.fs
        x0, x1 = gx + 1.0, gx + max(11.5, fs * 0.90)
        cy = c.g_base_y - _axis(fs)
        gap = max(1.6, fs * 0.12)
        return [
            c.stroke([(x0 + 2.2, cy - gap, 0.95), (x1 - 2.2, cy - gap, 0.95)], pen * 0.9),
            c.stroke([(x0 + 2.2, cy + gap, 0.95), (x1 - 2.2, cy + gap, 0.95)], pen * 0.9),
            c.stroke([(x0 + 3.2, cy - gap - 1.8, 0.9), (x0, cy, 1.05), (x0 + 3.2, cy + gap + 1.8, 0.9)], pen * 0.9),
            c.stroke([(x1 - 3.2, cy - gap - 1.8, 0.9), (x1, cy, 1.05), (x1 - 3.2, cy + gap + 1.8, 0.9)], pen * 0.9),
        ], (x0, cy - gap - 2.0, x1, cy + gap + 2.0)

    def _draw_box(self, key: str, c: _GlyphCell):
        """□ (d'Alembertian \\Box): square outline."""
        pen = c.pen_width(0.74)
        x0, y0 = c.gx + 1.2, c.g_base_y - 0.68 * c.fs
        s = max(6.5, c.fs * 0.52)
        return [
            c.stroke([(x0, y0, 0.95), (x0 + s, y0, 0.95)], pen),
            c.stroke([(x0 + s, y0, 0.95), (x0 + s, y0 + s, 0.95)], pen),
            c.stroke([(x0 + s, y0 + s, 0.95), (x0, y0 + s, 0.95)], pen),
            c.stroke([(x0, y0 + s, 0.95), (x0, y0, 0.95)], pen),
        ], (x0, y0, x0 + s, y0 + s)

    def _draw_triangle_dots(self, key: str, c: _GlyphCell):
        """∴ (\\therefore) and ∵ (\\because): three dots in a triangle."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - _axis(fs)
        d = max(2.6, fs * 0.21)
        coords = [(cx, cy - d), (cx - d, cy + d), (cx + d, cy + d)] if key == "∴" else [(cx - d, cy - d), (cx + d, cy - d), (cx, cy + d)]
        sts = [c.stroke([(px - 0.5, py, 1.12), (px + 0.5, py + 0.3, 1.12)], pen) for px, py in coords]
        return sts, (cx - d - 0.8, cy - d - 0.8, cx + d + 0.8, cy + d + 0.8)

    def _draw_cong_simeq(self, key: str, c: _GlyphCell):
        """≅ (\\cong) and ≃ (\\simeq): tilde over one or two bars."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - _axis(fs)
        w = max(7.0, fs * 0.56)
        ty = cy - 2.4
        tilde = [(cx - w * 0.5, ty + 0.9, 0.9), (cx - w * 0.17, ty - 0.9, 1.02), (cx + w * 0.17, ty + 0.9, 1.02), (cx + w * 0.5, ty - 0.9, 0.9)]
        sts = [c.stroke(tilde, pen * 0.92), c.stroke([(cx - w * 0.5, cy + 0.6, 0.96), (cx + w * 0.5, cy + 0.6, 0.96)], pen)]
        yb = cy + 0.8
        if key == "≅":
            yb = cy + 3.0
            sts.append(c.stroke([(cx - w * 0.5, yb, 0.96), (cx + w * 0.5, yb, 0.96)], pen))
        return sts, (cx - w * 0.5, ty - 1.2, cx + w * 0.5, yb + 0.8)

    def _draw_subseteq(self, key: str, c: _GlyphCell):
        """⊆ (\\subseteq): card ⊂ with a bar underneath."""
        pen = c.pen_width(0.74)
        s1, b1 = self._place_glyph("⊂", c)
        yb = b1[3] + 2.2
        s1.append(c.stroke([(b1[0], yb, 0.95), (b1[2], yb, 0.95)], pen))
        return s1, (b1[0], b1[1], b1[2], yb + 0.6)

    def _draw_emptyset(self, key: str, c: _GlyphCell):
        """∅ (\\emptyset): ring with a slash."""
        pen = c.pen_width(0.74)
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - 0.36 * c.fs
        r = max(3.6, c.fs * 0.28)
        ring = [(cx + r * math.cos(2 * math.pi * k / 12), cy + r * math.sin(2 * math.pi * k / 12), 0.98) for k in range(13)]
        sl = [(cx - r * 1.15, cy + r * 1.15, 0.92), (cx + r * 1.15, cy - r * 1.15, 0.96)]
        return [c.stroke(ring, pen), c.stroke(sl, pen)], (cx - r * 1.2, cy - r * 1.2, cx + r * 1.2, cy + r * 1.2)

    def _draw_circle_op(self, key: str, c: _GlyphCell):
        """∘ (\\circ): small ring."""
        pen = c.pen_width(0.74)
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - _axis(c.fs)
        r = max(2.0, c.fs * 0.16)
        ring = [(cx + r * math.cos(2 * math.pi * k / 10), cy + r * math.sin(2 * math.pi * k / 10), 0.98) for k in range(11)]
        return [c.stroke(ring, pen * 0.9)], (cx - r, cy - r, cx + r, cy + r)

    def _draw_delta(self, key: str, c: _GlyphCell):
        """Lowercase δ drawn organically (never falls back to Δ)."""
        pen = c.pen_width(0.74)
        fs = c.fs
        cx, cy = c.gx + 0.50 * c.adv, c.g_base_y - 0.28 * fs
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
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return [c.stroke(pts, pen)], (min(xs), min(ys), max(xs), max(ys))

    def _draw_star(self, key: str, c: _GlyphCell):
        """⋆ (\\star): asterisk-like cross."""
        pen = c.pen_width(0.74)
        cx, cy = c.gx + 0.5 * c.adv, c.g_base_y - _axis(c.fs)
        r = max(2.8, c.fs * 0.22)
        sts = [
            c.stroke([(cx, cy - r, 0.95), (cx, cy + r, 0.95)], pen * 0.88),
            c.stroke([(cx - r * 0.9, cy - r * 0.45, 0.95), (cx + r * 0.9, cy + r * 0.45, 0.95)], pen * 0.88),
            c.stroke([(cx + r * 0.9, cy - r * 0.45, 0.95), (cx - r * 0.9, cy + r * 0.45, 0.95)], pen * 0.88),
        ]
        return sts, (cx - r, cy - r, cx + r, cy + r)

    def _draw_not_partial(self, key: str, c: _GlyphCell):
        """Feynman slash \\not{\\partial} (private-use codepoint)."""
        pen = c.pen_width(0.74)
        s1, b1 = self._place_glyph("∂", c)
        sl = [
            (b1[0] - 1.2, b1[3] + 1.2, 0.85),
            (0.5 * (b1[0] + b1[2]) + self.rng.uniform(-0.4, 0.4), 0.5 * (b1[1] + b1[3]) + self.rng.uniform(-0.4, 0.4), 1.02),
            (b1[2] + 1.4, b1[1] - 1.2, 0.88),
        ]
        s1.append(c.stroke(sl, pen * 0.92))
        return s1, (b1[0] - 1.2, b1[1] - 1.2, b1[2] + 1.4, b1[3] + 1.2)

    def _draw_semicolon(self, key: str, c: _GlyphCell):
        """; built from card ',' plus a drawn dot above it."""
        pen = c.pen_width(0.74)
        g_base_y, fs = c.g_base_y, c.fs
        s_c, b_c = self._place_glyph(",", c)
        cx = 0.5 * (b_c[0] + b_c[2]) + self.rng.uniform(-0.3, 0.3)
        dy_dot = g_base_y - 0.36 * fs
        dot_st = c.stroke([(cx - 0.5, dy_dot, 1.1), (cx + 0.5, dy_dot + 0.4, 1.15), (cx, dy_dot - 0.3, 0.9)], pen)
        return [dot_st] + s_c, (min(b_c[0], cx - 0.8), min(b_c[1], dy_dot - 0.8), max(b_c[2], cx + 0.8), b_c[3])

    # ---- Native drawers: combining accents (always drawn, never looked up in the bank) ----

    def _draw_combining_accent(self, key: str, c: _GlyphCell):
        """Combining bar, dot, double dot, hat, tilde above the host glyph."""
        cx, ay = c.gx + 0.45 * c.adv, c.g_base_y - 0.85 * c.fs
        w = max(5.8, c.fs * 0.46)
        if key == "¯":
            return self._draw_overline(c, cx, ay, w)
        if key == "˙":
            pts = [(cx - 0.5, ay, 1.28), (cx + 0.5, ay + 0.4, 1.28)]
            return [c.stroke(pts, c.pen_width(0.74) * 0.94)], (cx - 1.0, ay - 1.0, cx + 1.0, ay + 1.0)
        if key == "¨":
            return self._draw_double_dot(c, cx, ay)
        if key == "^":
            return self._draw_caret(c, cx, ay, w)
        return self._draw_tilde_accent(c, cx, ay)

    def _draw_overline(self, c: _GlyphCell, cx: float, ay: float, w: float):
        """¯ bar: reuses the card's real '-' when available."""
        if "-" in self.bank:
            s_b, b_b = self._place_glyph("-", replace(c, g_base_y=ay + _axis(c.fs) * 0.72, fs=c.fs * 0.72))
            if s_b:
                return s_b, b_b
        pen = c.pen_width(0.74)
        t_j = self.rng.uniform(-0.7, 0.7)
        pts = [(cx - w * 0.5, ay + t_j, 0.98), (cx, ay - 0.35 + self.rng.uniform(-0.3, 0.3), 1.24), (cx + w * 0.5, ay - t_j, 0.94)]
        return [c.stroke(pts, pen * 0.94)], (cx - w * 0.5, ay - 1.5, cx + w * 0.5, ay + 1.5)

    def _draw_double_dot(self, c: _GlyphCell, cx: float, ay: float):
        pen = c.pen_width(0.74)
        d1 = [(cx - 2.0, ay + self.rng.uniform(-0.2, 0.2), 1.25), (cx - 1.3, ay + 0.3, 1.25)]
        d2 = [(cx + 1.3, ay + self.rng.uniform(-0.2, 0.2), 1.25), (cx + 2.0, ay + 0.3, 1.25)]
        return [c.stroke(d1, pen * 0.94), c.stroke(d2, pen * 0.94)], (cx - 2.4, ay - 1.0, cx + 2.4, ay + 1.0)

    def _draw_caret(self, c: _GlyphCell, cx: float, ay: float, w: float):
        """Organic hand-drawn caret: asymmetric peak, unequal legs, slight bow, real pressure."""
        pen = c.pen_width(0.74)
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
        all_x = [p[0] for p in s_l + s_r]
        all_y = [p[1] for p in s_l + s_r]
        return [c.stroke(s_l, pen * 0.95), c.stroke(s_r, pen * 0.95)], (min(all_x), min(all_y), max(all_x), max(all_y))

    def _draw_tilde_accent(self, c: _GlyphCell, cx: float, ay: float):
        """Smooth 13-point sinusoidal hand-drawn tilde with natural tilt and asymmetry."""
        fs = c.fs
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
        return [c.stroke(pts, c.pen_width(0.74) * 0.94)], (cx - tw * 0.5, ay - amp - 0.8, cx + tw * 0.5, ay + amp + 0.8)

    def _draw_vec_arrow(self, key: str, c: _GlyphCell):
        """\\vec{x}: combining right arrow placed cleanly above the host letter."""
        pen = c.pen_width(0.74)
        ay = c.g_base_y - 0.88 * c.fs
        x0, x1 = c.gx - 1.5, c.gx + max(6.5, c.fs * 0.52)
        kn = engine_knobs.current()
        if kn.hbar("rules"):
            shaft = [
                (x, y, 0.85 * w) for x, y, w in hbar_bank.hand_rule(x0, ay, x1, ay, self.rng, amp=kn.hbar_amp, max_dev=kn.vec_dev_pt or hbar_bank.MAX_DEV_PT)
            ]
        else:
            shaft = [(x0, ay, 0.85), (0.5 * (x0 + x1), ay - 0.3, 0.95), (x1, ay, 0.90)]
        head = [(x1 - 2.2, ay - 1.7, 0.85), (x1, ay, 1.0), (x1 - 2.2, ay + 1.6, 0.85)]
        return [c.stroke(shaft, pen * 0.85), c.stroke(head, pen * 0.85)], (x0, ay - 2.0, x1, ay + 2.0)


def _min_pair_gap(polys: list[np.ndarray]) -> float | None:
    """Closest approach between any two of `polys` (None with fewer than two)."""
    if len(polys) < 2:
        return None
    best = math.inf
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            d = np.linalg.norm(polys[i][:, None, :2] - polys[j][None, :, :2], axis=2)
            best = min(best, float(d.min()))
    return best


def _target_height(key: str, fs: float) -> float:
    """Target visual height of a glyph class, calibrated to font size `fs` (x-height ≈ 0.56 * fs)."""
    if key in TALL_OPS:
        return fs * 1.55
    if key in BRACKETS:
        return fs * 1.12
    if key in ASCENDERS:
        return fs * 0.84
    if key in DESCENDERS:
        return fs * 0.88
    if key in ("=", "≤", "≥", "≠", "±", "+", "→", "⇒"):
        return fs * 0.46
    if key in ("-",):
        return fs * 0.14
    if key in PUNCT_LOW or key in PUNCT_HIGH:
        return fs * 0.24
    return fs * 0.58


# Keys drawn natively only when the card has no glyph for them (compound symbols, math shapes).
_MISSING_GLYPH_DRAWERS = {
    "‖": LosslessPersonalBank._draw_double_bar,
    "∬": LosslessPersonalBank._draw_double_integral,
    "∮": LosslessPersonalBank._draw_contour_integral,
    "ħ": LosslessPersonalBank._draw_hbar,
    "∏": LosslessPersonalBank._draw_prod,
    "†": LosslessPersonalBank._draw_dagger,
    "∧": LosslessPersonalBank._draw_wedge,
    "⌣": LosslessPersonalBank._draw_smile,
    "⋮": LosslessPersonalBank._draw_vdots,
    "Π": LosslessPersonalBank._draw_capital_pi,
    "Θ": LosslessPersonalBank._draw_theta,
    "℘": LosslessPersonalBank._draw_weierstrass,
    "⊗": LosslessPersonalBank._draw_circled_op,
    "⊕": LosslessPersonalBank._draw_circled_op,
    "≪": LosslessPersonalBank._draw_ll_gg,
    "≫": LosslessPersonalBank._draw_ll_gg,
    "≻": LosslessPersonalBank._draw_succ_prec,
    "≺": LosslessPersonalBank._draw_succ_prec,
    "⪰": LosslessPersonalBank._draw_succ_prec,
    "⪯": LosslessPersonalBank._draw_succ_prec,
    "∖": LosslessPersonalBank._draw_setminus,
    "⇔": LosslessPersonalBank._draw_iff,
    "□": LosslessPersonalBank._draw_box,
    "∴": LosslessPersonalBank._draw_triangle_dots,
    "∵": LosslessPersonalBank._draw_triangle_dots,
    "≅": LosslessPersonalBank._draw_cong_simeq,
    "≃": LosslessPersonalBank._draw_cong_simeq,
    "⊆": LosslessPersonalBank._draw_subseteq,
    "∅": LosslessPersonalBank._draw_emptyset,
    "∘": LosslessPersonalBank._draw_circle_op,
    "δ": LosslessPersonalBank._draw_delta,
    "⋆": LosslessPersonalBank._draw_star,
    ";": LosslessPersonalBank._draw_semicolon,
}

# Keys always drawn natively (layout marks and private-use glyphs).
_ALWAYS_GLYPH_DRAWERS = {
    "⃗": LosslessPersonalBank._draw_vec_arrow,
    "…": LosslessPersonalBank._draw_dots,
    "⋯": LosslessPersonalBank._draw_dots,
    "⋱": LosslessPersonalBank._draw_ddots,
    "¯": LosslessPersonalBank._draw_combining_accent,
    "˙": LosslessPersonalBank._draw_combining_accent,
    "¨": LosslessPersonalBank._draw_combining_accent,
    "^": LosslessPersonalBank._draw_combining_accent,
    "~": LosslessPersonalBank._draw_combining_accent,
    "": LosslessPersonalBank._draw_not_partial,
}
