"""
tex_box_engine.py — First-Principles Recursive TeX-Box 2D Handwriting Layout Engine.

Walks matplotlib._mathtext's EXACT hierarchical AST (Hlist / Vlist / Char / Rule / Kern / Glue)
from the leaves up instead of flattening to coordinates and guessing!
Guarantees by construction:
  - 0% overlap in arbitrarily nested fractions, stretching radicals (\\sqrt), stacked limits (\\sum, \\lim),
    and vector accents (\\vec, \\hat, \\bar, \\dot).
  - Automatic 10x personal ligature fusion (dx, dt, dy, du, dv, sin, cos, tan, ln, lim, exp, log, sec, det).
  - Native support for 2D matrices (\\begin{pmatrix}, \\begin{bmatrix}, \\begin{vmatrix}) and
    piecewise systems (\\begin{cases}) with tall stretching hand-drawn delimiters!
  - Gentle line-level humanization (baseline drift wave + subtle slant) applied AFTER exact 2D assembly.
"""
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from matplotlib._mathtext import (
    AutoHeightChar,
    Char,
    Glue,
    Hlist,
    Kern,
    Parser,
    Rule,
    StixFonts,
    Vlist,
)
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import LoadFlags

from .pdf_layout import shift_stroke_xy, synthesize_answer_box, synthesize_hand_rule

_mt_parser = Parser()
_mt_fonts = StixFonts(FontProperties(size=18.0), LoadFlags.NO_HINTING)

WIDE_OPS = {
    "=", "⇒", "⇔", "→", "≤", "≥", "≠", "<", ">", "≈", "≡", "∝", "∈", "∉",
    "⊂", "⊆", "∪", "∩", "≪", "≫", "≻", "≺", "⪰", "⪯", "≅", "≃", "⊥", "∥",
}
MED_OPS = {"+", "-", "±", "−", "×", "·", "⋅", "⊗", "⊕", "∖", "∘", "⋆", "∧", "⌣"}
ACCENT_NAMES = {
    r"\combiningrightarrowabove", r"\vec", "\u20d7",
    r"\hat", r"\bar", r"\overline", r"\dot", r"\ddot", r"\tilde",
    r"\circumflexaccent", r"\combiningcircumflexaccent", r"\combiningtilde",
    r"\combiningoverline", r"\combiningdotabove", r"\combiningdiaeresis",
    "^", "~", "¯", "˙", "¨", "⃗", "\u0302", "\u0303", "\u0304", "\u0307",
}
CHAR_CMD_MAP = {
    r"\pm": "±", r"\mp": "±", r"\times": "×", r"\cdot": "·", r"\leq": "≤", r"\le": "≤",
    r"\geq": "≥", r"\ge": "≥", r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\equiv": "≡",
    r"\propto": "∝", r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\subseteq": "⊆",
    r"\cup": "∪", r"\cap": "∩", r"\setminus": "∖", r"\emptyset": "∅", r"\varnothing": "∅",
    r"\forall": "∀", r"\exists": "∃", r"\perp": "⊥", r"\parallel": "∥", r"\sim": "~",
    r"\cong": "≅", r"\simeq": "≃", r"\ll": "≪", r"\gg": "≫",
    r"\succ": "≻", r"\prec": "≺", r"\succeq": "⪰", r"\preceq": "⪯",
    r"\otimes": "⊗", r"\oplus": "⊕", r"\bigotimes": "⊗", r"\bigoplus": "⊕",
    r"\circ": "∘", r"\star": "⋆", r"\mid": "|",
    r"\to": "→", r"\rightarrow": "→", r"\longrightarrow": "→",
    r"\Rightarrow": "⇒", r"\implies": "⇒", r"\Leftrightarrow": "⇔", r"\iff": "⇔",
    r"\infty": "∞", r"\Box": "□", r"\therefore": "∴", r"\because": "∵",
    r"\int": "∫", r"\iint": "∬", r"\oint": "∮", r"\sum": "∑", r"\prod": "∏",
    r"\partial": "∂", r"\nabla": "∇", r"\hbar": "ħ", r"\ell": "l", r"\prime": "'",
    r"\wp": "℘", r"\dagger": "†", r"\wedge": "∧", r"\smile": "⌣",
    r"\dots": "…", r"\ldots": "…", r"\cdots": "⋯", r"\ddots": "⋱", r"\vdots": "⋮",
    r"\middle": "|", r"\langle": "<", r"\rangle": ">", r"\Vert": "‖", r"\|": "‖", r"\vert": "|",
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ", r"\vartheta": "θ",
    r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ",
    r"\pi": "π", r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ",
    r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
    r"\Delta": "Δ", r"\Gamma": "Γ", r"\Lambda": "Λ", r"\Omega": "Ω",
    r"\Phi": "Φ", r"\Psi": "Ψ", r"\Sigma": "Σ", r"\Pi": "Π", r"\Theta": "Θ",
    r"\combiningrightarrowabove": "\u20d7",
    r"\circumflexaccent": "^", r"\combiningcircumflexaccent": "^", "\u0302": "^",
    r"\combiningtilde": "~", "\u0303": "~",
    r"\combiningoverline": "¯", "\u0304": "¯",
    r"\combiningdotabove": "˙", "\u0307": "˙",
    r"\combiningdiaeresis": "¨",
    r"\{": "{", r"\}": "}", r"\ ": " ", r"\,": " ", r"\;": " ", r"\quad": "  ", r"\qquad": "   ",
}

SUPPORTED_ENVS = {"pmatrix", "bmatrix", "vmatrix", "matrix", "cases", "aligned"}


@dataclass
class Box:
    """Rendered 2D handwritten rigid box in local coordinates (origin y=0 is baseline)."""
    strokes: List[Dict[str, Any]]
    minx: float
    miny: float
    maxx: float
    maxy: float
    sym: str = ""
    is_block: bool = False
    is_space: bool = False
    space_w: float = 0.0
    is_script: bool = False

    @property
    def w(self) -> float:
        return self.space_w if self.is_space else max(0.0, self.maxx - self.minx)

    @property
    def h(self) -> float:
        return max(0.0, self.maxy - self.miny)

    def shifted(self, dx: float, dy: float) -> "Box":
        if self.is_space:
            return Box([], self.minx + dx, self.miny + dy, self.maxx + dx, self.maxy + dy,
                       sym=self.sym, is_block=self.is_block, is_space=True, space_w=self.space_w, is_script=self.is_script)
        sts = [shift_stroke_xy(s, dx, dy) for s in self.strokes]
        return Box(sts, self.minx + dx, self.miny + dy, self.maxx + dx, self.maxy + dy,
                   sym=self.sym, is_block=self.is_block, is_script=self.is_script)


def _norm_char(c: str) -> str:
    return CHAR_CMD_MAP.get(c, c)


def _is_sqrt_node(node) -> bool:
    if isinstance(node, AutoHeightChar):
        return any(isinstance(ch, Char) and ch.c in ("√", r"\sqrt") for ch in getattr(node, "children", []))
    if isinstance(node, Char) and node.c in ("√", r"\sqrt"):
        return True
    return False


def _is_accent_box(node) -> Optional[str]:
    """If a Vlist child is a single combining accent (\\vec, \\hat, \\bar, \\dot), return its symbol."""
    chars = []
    def collect(n):
        if isinstance(n, Char):
            chars.append(n.c)
        elif isinstance(n, (Hlist, Vlist)):
            for ch in n.children:
                collect(ch)
    collect(node)
    if len(chars) == 1 and chars[0] in ACCENT_NAMES:
        return _norm_char(chars[0])
    return None


def _organic_segment(
    x0: float, y0: float, x1: float, y1: float, rng: random.Random,
    bow_amp: float = 1.1, wob_amp: float = 0.45, n_pts: int = 9,
) -> List[Tuple[float, float, float]]:
    """Hand-drawn segment with natural wrist arc, gentle 2-harmonic tremor, and organic pen pressure."""
    dx, dy = x1 - x0, y1 - y0
    L = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / L, dx / L
    bow = rng.uniform(-bow_amp, bow_amp)
    wob = rng.uniform(0.35, 1.0) * wob_amp
    freq = rng.uniform(1.7, 2.8)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    pts = []
    for i in range(n_pts):
        t = i / max(1, n_pts - 1)
        perp = bow * math.sin(math.pi * t) + wob * math.sin(freq * math.pi * t + phase) * math.sin(math.pi * t)
        w = 0.68 + 0.48 * math.sin(math.pi * (0.14 + 0.72 * t)) + rng.uniform(-0.04, 0.04)
        pts.append((x0 + dx * t + nx * perp, y0 + dy * t + ny * perp, max(0.48, w)))
    return pts


def _draw_tall_delimiter(kind: str, x: float, y_top: float, y_bot: float, page_idx: int, rng: random.Random) -> Tuple[List[dict], Tuple[float, float, float, float]]:
    """Synthesize an organic hand-drawn tall delimiter: '(', ')', '[', ']', '|', '{'."""
    h = max(16.0, y_bot - y_top)
    ym = 0.5 * (y_top + y_bot)
    w_s = 0.58
    slant = rng.uniform(-1.6, 1.8) * min(1.5, h / 65.0)
    if kind == "|":
        pts = _organic_segment(x + slant * 0.5, y_top + rng.uniform(-0.8, 0.8), x - slant * 0.5, y_bot + rng.uniform(-0.8, 0.8),
                               rng, bow_amp=min(2.0, h * 0.03), wob_amp=0.55, n_pts=max(8, int(h / 7)))
        xs = [p[0] for p in pts]
        return [{"page": page_idx, "pts": pts, "width": w_s}], (min(xs), y_top, max(xs), y_bot)
    if kind in ("(", ")"):
        # True elliptical arc: sin(pi*t)**0.55 gives a gentle near-vertical middle and smooth inward-curving tips
        # (eliminating the pointy `< >` V-kink caused by plain sin(pi*t) having max curvature at t=0.5!).
        bulge = (-min(8.2, h * 0.16) if kind == "(" else min(8.2, h * 0.16)) * rng.uniform(0.88, 1.12)
        asym = rng.uniform(-0.05, 0.05)
        wob_p = rng.uniform(0.0, 2.0 * math.pi)
        pts = []
        n_p = max(13, int(h / 5))
        for i in range(n_p):
            t = i / (n_p - 1)
            st_val = max(0.0, math.sin(math.pi * max(0.0, min(1.0, t + asym * t * (1.0 - t)))))
            arc = st_val ** 0.55
            px = x + slant * (0.5 - t) + bulge * arc + 0.38 * math.sin(2.4 * math.pi * t + wob_p) * st_val
            py = y_top + h * t
            pts.append((px, py, 0.72 + 0.38 * st_val + rng.uniform(-0.04, 0.04)))
        xs = [p[0] for p in pts]
        return [{"page": page_idx, "pts": pts, "width": w_s}], (min(xs), y_top, max(xs), y_bot)
    if kind in ("[", "]"):
        # Organic hand-drawn square bracket: 3 crisp strokes (preserves corners) with slight slant,
        # uneven top/bottom lip lengths & angles, gentle vertical bow, and subtle natural corner overlap!
        lip_base = 5.8 if kind == "[" else -5.8
        lip_top = lip_base * rng.uniform(0.82, 1.22)
        lip_bot = lip_base * rng.uniform(0.82, 1.22)
        xt = x + slant * 0.5
        xb = x - slant * 0.5
        yt0 = y_top + rng.uniform(-0.9, 0.9)
        yb0 = y_bot + rng.uniform(-0.9, 0.9)
        s_top = {
            "page": page_idx,
            "pts": _organic_segment(xt + lip_top, yt0 + rng.uniform(-1.1, 1.1), xt - 0.35 * (1 if kind == "[" else -1), yt0, rng, bow_amp=0.55, wob_amp=0.22, n_pts=5),
            "width": w_s,
        }
        s_mid = {
            "page": page_idx,
            "pts": _organic_segment(xt, yt0 - rng.uniform(0.0, 0.8), xb, yb0 + rng.uniform(0.0, 0.8), rng, bow_amp=min(2.2, h * 0.032), wob_amp=0.65, n_pts=max(9, int(h / 7))),
            "width": w_s,
        }
        s_bot = {
            "page": page_idx,
            "pts": _organic_segment(xb - 0.35 * (1 if kind == "[" else -1), yb0, xb + lip_bot, yb0 + rng.uniform(-1.1, 1.1), rng, bow_amp=0.55, wob_amp=0.22, n_pts=5),
            "width": w_s,
        }
        all_x = [p[0] for st in (s_top, s_mid, s_bot) for p in st["pts"]]
        all_y = [p[1] for st in (s_top, s_mid, s_bot) for p in st["pts"]]
        return [s_top, s_mid, s_bot], (min(all_x), min(all_y), max(all_x), max(all_y))
    if kind == "‖":
        s1, b1 = _draw_tall_delimiter("|", x - 1.6, y_top, y_bot, page_idx, rng)
        s2, b2 = _draw_tall_delimiter("|", x + 1.6, y_top, y_bot, page_idx, rng)
        return s1 + s2, (min(b1[0], b2[0]), y_top, max(b1[2], b2[2]), y_bot)
    if kind in ("<", ">"):
        sgn = -1.0 if kind == "<" else 1.0
        w = min(7.5, h * 0.18)
        ym_j = ym + rng.uniform(-1.0, 1.0)
        s1 = {"page": page_idx, "pts": _organic_segment(x - sgn * w * 0.5, y_top, x + sgn * w * 0.5, ym_j, rng, bow_amp=0.6, wob_amp=0.25, n_pts=6), "width": w_s}
        s2 = {"page": page_idx, "pts": _organic_segment(x + sgn * w * 0.5, ym_j, x - sgn * w * 0.5, y_bot, rng, bow_amp=0.6, wob_amp=0.25, n_pts=6), "width": w_s}
        xs = [p[0] for st in (s1, s2) for p in st["pts"]]
        return [s1, s2], (min(xs), y_top, max(xs), y_bot)
    if kind in ("{", "}"):
        # Two organic hand-drawn strokes meeting at a sharp hand-written cusp!
        sgn = 1.0 if kind == "{" else -1.0
        lip_t = 5.5 * sgn * rng.uniform(0.85, 1.18)
        lip_b = 5.5 * sgn * rng.uniform(0.85, 1.18)
        ym_j = ym + rng.uniform(-1.8, 1.8)
        cusp_x = x - sgn * rng.uniform(3.6, 4.9)
        xt = x + slant * 0.45
        xb = x - slant * 0.45
        upper = [
            (xt + lip_t, y_top + rng.uniform(-0.8, 1.0), 0.76),
            (xt + sgn * 1.0 + rng.uniform(-0.5, 0.5), y_top + h * 0.07, 0.96),
            (xt + sgn * 0.6 + rng.uniform(-0.7, 0.7), y_top + h * 0.24, 1.04),
            (x + sgn * 0.5 + rng.uniform(-0.7, 0.7), ym_j - h * 0.13, 1.02),
            (x - sgn * 0.5 + rng.uniform(-0.4, 0.4), ym_j - h * 0.04, 1.06),
            (cusp_x, ym_j, 1.12),
        ]
        lower = [
            (cusp_x, ym_j, 1.12),
            (x - sgn * 0.5 + rng.uniform(-0.4, 0.4), ym_j + h * 0.04, 1.06),
            (x + sgn * 0.5 + rng.uniform(-0.7, 0.7), ym_j + h * 0.13, 1.02),
            (xb + sgn * 0.6 + rng.uniform(-0.7, 0.7), y_bot - h * 0.24, 1.04),
            (xb + sgn * 1.0 + rng.uniform(-0.5, 0.5), y_bot - h * 0.07, 0.96),
            (xb + lip_b, y_bot + rng.uniform(-1.0, 0.8), 0.76),
        ]
        xs = [p[0] for p in upper + lower]
        return [
            {"page": page_idx, "pts": upper, "width": w_s},
            {"page": page_idx, "pts": lower, "width": w_s},
        ], (min(xs), y_top, max(xs), y_bot)
    return [], (x, y_top, x, y_bot)


def _sample_box_points(box: Box, dy: float = 0.0) -> List[Tuple[float, float]]:
    """Sample ink points from a Box (fast cubic Bezier 4-pt sampling + polyline points) for silhouette kerning."""
    pts: List[Tuple[float, float]] = []
    for st in box.strokes:
        if "raw_bezier" in st:
            ox, oy, cmds = st["raw_bezier"]
            cx, cy = ox, oy
            for c in cmds:
                op = c[0]
                if op == "M":
                    cx, cy = ox + c[1], oy + c[2]
                    pts.append((cx, cy + dy))
                elif op == "C":
                    x1, y1 = ox + c[1], oy + c[2]
                    x2, y2 = ox + c[3], oy + c[4]
                    x3, y3 = ox + c[5], oy + c[6]
                    for t in (0.33, 0.67, 1.0):
                        u = 1.0 - t
                        px = u*u*u*cx + 3*u*u*t*x1 + 3*u*t*t*x2 + t*t*t*x3
                        py = u*u*u*cy + 3*u*u*t*y1 + 3*u*t*t*y2 + t*t*t*y3
                        pts.append((px, py + dy))
                    cx, cy = x3, y3
                elif op == "L":
                    cx, cy = ox + c[1], oy + c[2]
                    pts.append((cx, cy + dy))
        elif "pts" in st:
            for p in st["pts"]:
                pts.append((p[0], p[1] + dy))
    return pts


def _optical_x_target(prev_box: Box, cur_box: Box, cur_sy: float, desired_gap: float) -> float:
    """
    Silhouette-based 10-band optical kerning with 2D Euclidean safety envelope:
    Pads vertical bands by ±1.5pt AND checks minimum 2D point-to-point clearance so superscripts
    like |E|^2, |H|^2, s^2, Y^u NEVER collide or glue onto their host strokes!
    """
    # Never tuck scripts past thin vertical bars (e.g. |E|^2)
    if prev_box.sym in ("|", "‖", "]", ")", "}"):
        return prev_box.maxx + max(desired_gap, 1.55)

    pad_y = 1.6
    y_lo = max(prev_box.miny, cur_box.miny + cur_sy) - pad_y
    y_hi = min(prev_box.maxy, cur_box.maxy + cur_sy) + pad_y
    if y_hi - y_lo < 1.5 or not prev_box.strokes or not cur_box.strokes:
        return prev_box.maxx + max(desired_gap, 1.35)

    n_bands = 10
    p_pts = _sample_box_points(prev_box, 0.0)
    c_pts = _sample_box_points(cur_box, cur_sy)
    if not p_pts or not c_pts:
        return prev_box.maxx + max(desired_gap, 1.35)

    safe_gap = max(desired_gap, 1.55)
    inv_h = n_bands / max(1.0, y_hi - y_lo)
    p_right = [-1e9] * n_bands
    c_left = [1e9] * n_bands
    for x, y in p_pts:
        if y_lo <= y <= y_hi:
            bi = min(n_bands - 1, max(0, int((y - y_lo) * inv_h)))
            # Dilate prev_box ink into immediate adjacent bands (±1) for 2D diagonal clearance!
            for nb in (max(0, bi - 1), bi, min(n_bands - 1, bi + 1)):
                if x > p_right[nb]:
                    p_right[nb] = x
    for x, y in c_pts:
        if y_lo <= y <= y_hi:
            bi = min(n_bands - 1, max(0, int((y - y_lo) * inv_h)))
            if x < c_left[bi]:
                c_left[bi] = x

    best_shift = -1e9
    for bi in range(n_bands):
        if p_right[bi] > -1e8 and c_left[bi] < 1e8:
            need = p_right[bi] + safe_gap - c_left[bi]
            if need > best_shift:
                best_shift = need

    if best_shift < -1e8:
        return prev_box.maxx + safe_gap
    target_minx = cur_box.minx + best_shift
    # Gentle tuck-in cap (at most 22% of cur_box width or 2.4pt) so letters never collide!
    min_allowed = prev_box.maxx - min(2.4, cur_box.w * 0.22)
    return max(min_allowed, min(prev_box.maxx + safe_gap + 1.0, target_minx))


class TeXBoxRenderer:
    def __init__(self, bank, rng: random.Random, page_idx: int = 0, base_fs: float = 13.5):
        self.bank = bank
        self.placer = bank.make_glyph_placer(page_idx=page_idx)
        self.rng = rng
        self.page_idx = page_idx
        self.base_fs = base_fs
        # Separate math ligatures (used in math mode) vs English prose ligatures (used in \text{...})!
        _math_lig_set = {"sin", "cos", "tan", "sec", "lim", "exp", "log", "det", "ln", "dx", "dt", "dy", "du", "dv", "mod"}
        self.ligatures = sorted([k for k in bank.bank.keys() if k in _math_lig_set], key=len, reverse=True)
        self.english_ligatures = sorted([k for k in bank.bank.keys() if len(k) >= 2 and k.isalpha() and k.islower()], key=len, reverse=True)

    def _render_symbol(self, sym: str, fs: float) -> Box:
        # Keep prime `'` crisp and legible (never double-shrunk to a microscopic 2pt speck!)
        if sym == "'":
            eff_fs = max(fs * 1.18, self.base_fs * 0.85)
        else:
            eff_fs = fs * 0.82 if fs < self.base_fs * 0.85 else fs
        sts, bb = self.placer(sym, 0.0, 0.0, eff_fs, max(eff_fs * 0.48, 4.0), eff_fs * 0.7, 0.0, 0.0)
        if not sts:
            return Box([], 0.0, -eff_fs * 0.5, eff_fs * 0.4, 0.0, sym=sym)
        # Shift horizontally so minx == 0.0 (pure relative local coordinates!)
        dx = -bb[0]
        sts = [shift_stroke_xy(s, dx, 0.0) for s in sts]
        return Box(sts, 0.0, bb[1], bb[2] - bb[0], bb[3], sym=sym)

    def _render_ligature(self, lig: str, fs: float) -> Box:
        eff_fs = fs * 0.82 if fs < self.base_fs * 0.85 else fs
        chosen = self.bank.pick_size_matched(lig, eff_fs * 0.65)
        if chosen is None:
            return self._render_symbol(lig[0], fs)
        # Use bank's exact calibrated transform via placer!
        sts, bb = self.placer(lig, 0.0, 0.0, eff_fs, eff_fs * 0.52 * len(lig), eff_fs * 0.7, 0.0, 0.0)
        if not sts:
            return Box([], 0.0, -eff_fs * 0.5, eff_fs * 0.5 * len(lig), 0.0, sym=lig)
        dx = -bb[0]
        sts = [shift_stroke_xy(s, dx, 0.0) for s in sts]
        return Box(sts, 0.0, bb[1], bb[2] - bb[0], bb[3], sym=lig, is_block=False)

    def _render_radical(self, radicand_node) -> Box:
        inner = self.render_node(radicand_node)
        if inner is None or not inner.strokes:
            return self._render_symbol("√", self.base_fs)
        rad_top = inner.miny - 4.2
        rad_bot = inner.maxy + 1.2
        hook_w = max(8.5, min(13.0, (rad_bot - rad_top) * 0.38))
        # Shift radicand well to the right of the crisp radical corner (rad_left) so NOTHING can ever touch!
        inner_s = inner.shifted(hook_w + 4.5, 0.0)
        rad_left = hook_w
        rad_right = inner_s.maxx + 4.0
        hx0 = 0.0
        hy_mid = rad_top + 0.58 * (rad_bot - rad_top)
        vx = hx0 + 0.48 * hook_w
        # 3 SEPARATE organic hand-drawn strokes (tick+down, slightly curved steep up-stroke, tilted/bowed overbar)
        # preserves sharp top corner so it NEVER cuts into the radicand while looking genuinely handwritten!
        hy_j = hy_mid + self.rng.uniform(-1.0, 1.0)
        vx_j = vx + self.rng.uniform(-0.7, 0.7)
        vb_j = rad_bot + self.rng.uniform(-0.6, 0.9)
        top_j = rad_top + self.rng.uniform(-0.8, 0.5)
        st_down = {
            "page": self.page_idx,
            "pts": [
                (hx0, hy_j + self.rng.uniform(0.5, 1.6), 0.75),
                (hx0 + 0.24 * hook_w, hy_j - self.rng.uniform(0.4, 1.2), 0.98),
                (0.5 * (hx0 + 0.24 * hook_w + vx_j) + self.rng.uniform(-0.5, 0.5), 0.5 * (hy_j + vb_j), 1.06),
                (vx_j, vb_j, 1.15),
            ],
            "width": 0.58,
        }
        st_up = {
            "page": self.page_idx,
            "pts": _organic_segment(vx_j, vb_j, rad_left + self.rng.uniform(-0.5, 0.5), top_j, self.rng, bow_amp=0.95, wob_amp=0.35, n_pts=7),
            "width": 0.58,
        }
        st_bar = {
            "page": self.page_idx,
            "pts": synthesize_hand_rule(rad_left - 0.4, top_j, rad_right + self.rng.uniform(-1.0, 1.6), top_j + self.rng.uniform(-0.8, 0.8), self.rng),
            "width": 0.56,
        }
        return Box(
            [st_down, st_up, st_bar] + inner_s.strokes,
            0.0, rad_top - 1.5, rad_right, rad_bot,
            sym="√", is_block=True,
        )

    def _render_vlist(self, node: Vlist) -> Optional[Box]:
        # Filter out zero-size spacing boxes / empty Hlists
        meaningful = []
        for ch in node.children:
            if isinstance(ch, Rule):
                meaningful.append(("rule", ch))
            elif isinstance(ch, (Kern, Glue)):
                continue
            else:
                b = self.render_node(ch)
                if b is not None and (b.strokes or b.is_space):
                    meaningful.append(("box", ch, b))

        if not meaningful:
            return None

        # Pattern 1: FRACTION ([above..., Rule, below...])
        rule_indices = [i for i, m in enumerate(meaningful) if m[0] == "rule"]
        if len(rule_indices) == 1:
            ri = rule_indices[0]
            above = [m[2] for m in meaningful[:ri] if m[0] == "box" and m[2].strokes]
            below = [m[2] for m in meaningful[ri + 1:] if m[0] == "box" and m[2].strokes]
            if above and below:
                num = above[0]
                den = below[0]
                bar_y = -0.34 * self.base_fs  # exact math axis!
                frac_w = max(num.w, den.w, 12.0) + 7.0
                cx = 0.5 * frac_w
                # Guaranteed >= 4.0pt clearance ABOVE bar and >= 4.6pt BELOW bar!
                num_s = num.shifted(cx - 0.5 * (num.minx + num.maxx), (bar_y - 4.0) - num.maxy)
                den_s = den.shifted(cx - 0.5 * (den.minx + den.maxx), (bar_y + 4.6) - den.miny)
                bar_st = {
                    "page": self.page_idx,
                    "pts": synthesize_hand_rule(0.0, bar_y, frac_w, bar_y, self.rng),
                    "width": 0.58,
                }
                sts = num_s.strokes + [bar_st] + den_s.strokes
                return Box(
                    sts,
                    min(0.0, num_s.minx, den_s.minx),
                    min(num_s.miny, bar_y - 2.0),
                    max(frac_w, num_s.maxx, den_s.maxx),
                    max(den_s.maxy, bar_y + 2.0),
                    sym="/", is_block=True,
                )
            elif below and not above:
                # Overbar only (e.g. \overline{x})
                b0 = below[0]
                bar_y = b0.miny - 3.2
                bar_st = {
                    "page": self.page_idx,
                    "pts": synthesize_hand_rule(b0.minx - 1.0, bar_y, b0.maxx + 1.0, bar_y, self.rng),
                    "width": 0.54,
                }
                return Box(b0.strokes + [bar_st], b0.minx - 1.0, bar_y - 1.0, b0.maxx + 1.0, b0.maxy, sym="¯", is_block=True)

        boxes = [(m[1], m[2]) for m in meaningful if m[0] == "box" and m[2].strokes]
        if not boxes:
            return None
        if len(boxes) == 1:
            return boxes[0][1]

        # Pattern 2: COMBINING ACCENT (\vec{E}, \hat{u}, \dot{x}, ...)
        acc_sym = _is_accent_box(boxes[0][0])
        if acc_sym is not None and len(boxes) == 2:
            acc_b, base_b = boxes[0][1], boxes[1][1]
            cx = 0.5 * (base_b.minx + base_b.maxx)
            acx = 0.5 * (acc_b.minx + acc_b.maxx)
            acc_s = acc_b.shifted(cx - acx, (base_b.miny - 3.0) - acc_b.maxy)
            return Box(
                base_b.strokes + acc_s.strokes,
                min(base_b.minx, acc_s.minx),
                min(base_b.miny, acc_s.miny),
                max(base_b.maxx, acc_s.maxx),
                max(base_b.maxy, acc_s.maxy),
                sym=base_b.sym, is_block=True,
            )

        # Pattern 3: SUP+SUB LIMIT PAIR (2 compact boxes, e.g. n_i^2, N_D^+, G_{\mu\nu}^a, \int_0^\pi)
        if len(boxes) == 2 and boxes[0][1].h < self.base_fs * 0.95 and boxes[1][1].h < self.base_fs * 0.95:
            up_b, lo_b = boxes[0][1], boxes[1][1]
            # Snug, authentic sup+sub embrace: upper hugs host's upper-right shoulder, lower drops cleanly below baseline!
            up_s = up_b.shifted(-up_b.minx, (-self.base_fs * 0.48) - up_b.maxy)
            lo_s = lo_b.shifted(-lo_b.minx, (-self.base_fs * 0.14) - lo_b.miny)
            sts = up_s.strokes + lo_s.strokes
            return Box(
                sts,
                min(up_s.minx, lo_s.minx), min(up_s.miny, lo_s.miny),
                max(up_s.maxx, lo_s.maxx), max(up_s.maxy, lo_s.maxy),
                sym="", is_block=False, is_script=True,
            )

        # Pattern 4: STACKED OPERATOR (\sum_{i=1}^n, \lim_{n->inf}, \prod)
        # Find the anchor (tallest/main operator box, usually index 1 if 3 items or index 0 if 2 items)
        anchor_idx = 1 if len(boxes) >= 3 else 0
        # If 2 items and the second one is taller (e.g. upper limit + sum), anchor on second
        if len(boxes) == 2 and boxes[1][1].h > boxes[0][1].h * 1.15:
            anchor_idx = 1

        max_w = max(b.w for _, b in boxes)
        cx = 0.5 * max_w
        placed_b: List[Optional[Box]] = [None] * len(boxes)
        anchor = boxes[anchor_idx][1]
        placed_b[anchor_idx] = anchor.shifted(cx - 0.5 * (anchor.minx + anchor.maxx), 0.0)

        # Stack items ABOVE anchor upwards with >= 2.8pt gap
        cur_top = placed_b[anchor_idx].miny
        for i in range(anchor_idx - 1, -1, -1):
            b = boxes[i][1]
            bs = b.shifted(cx - 0.5 * (b.minx + b.maxx), (cur_top - 2.8) - b.maxy)
            placed_b[i] = bs
            cur_top = bs.miny

        # Stack items BELOW anchor downwards with >= 3.0pt gap
        cur_bot = placed_b[anchor_idx].maxy
        for i in range(anchor_idx + 1, len(boxes)):
            b = boxes[i][1]
            bs = b.shifted(cx - 0.5 * (b.minx + b.maxx), (cur_bot + 3.0) - b.miny)
            placed_b[i] = bs
            cur_bot = bs.maxy

        all_b = [b for b in placed_b if b is not None]
        sts = [s for b in all_b for s in b.strokes]
        return Box(
            sts,
            min(b.minx for b in all_b), min(b.miny for b in all_b),
            max(b.maxx for b in all_b), max(b.maxy for b in all_b),
            sym=anchor.sym, is_block=True,
        )

    def _render_hlist(self, node: Hlist) -> Optional[Box]:
        ch_list = node.children
        n = len(ch_list)
        rendered: List[Tuple[Box, float]] = []  # (box, shift_y)
        i = 0
        while i < n:
            ch = ch_list[i]

            # Pattern A: Square root = [AutoHeightChar('√'), Vlist([Rule, radicand])]
            if _is_sqrt_node(ch) and i + 1 < n and isinstance(ch_list[i + 1], Vlist):
                rad_v = ch_list[i + 1]
                rad_children = [c for c in rad_v.children if not isinstance(c, (Rule, Kern, Glue))]
                if rad_children:
                    rb = self._render_radical(rad_children[-1])
                    rendered.append((rb, 0.0))
                    i += 2
                    continue

            # Pattern B: Ligature fusion across consecutive Char nodes!
            if isinstance(ch, Char) and ch.c.isalpha():
                matched_lig = None
                for lig in self.ligatures:
                    L = len(lig)
                    if i + L <= n and all(isinstance(ch_list[i + k], Char) and ch_list[i + k].c == lig[k] for k in range(L)):
                        matched_lig = lig
                        break
                if matched_lig is not None:
                    lb = self._render_ligature(matched_lig, ch.fontsize)
                    rendered.append((lb, 0.0))
                    i += len(matched_lig)
                    continue

            # Pattern C: Explicit whitespace glue/kern (e.g. `\ `, `\,`, `\quad`, or operator trailing kern like `\dim `)
            if isinstance(ch, (Kern, Glue)):
                w = float(getattr(ch, "width", 0.0))
                if w >= 2.0:
                    rendered.append((Box([], 0, 0, 0, 0, is_space=True, space_w=min(18.0, max(3.6, w * 1.15))), 0.0))
                elif w >= 1.5 and i == n - 1:
                    rendered.append((Box([], 0, 0, 0, 0, is_space=True, space_w=4.8), 0.0))
                i += 1
                continue

            b = self.render_node(ch)
            if b is not None and (b.strokes or b.is_space):
                # Vlist blocks (fractions, stacked \sum/\lim, accents) are ALREADY anchored to y=0 / math axis!
                # Only apply matplotlib's shift_amount to Hlist sub/superscripts!
                if isinstance(ch, Vlist):
                    sh = 0.0
                else:
                    sh = float(getattr(ch, "shift_amount", 0.0))
                    if sh < -1.0:
                        sh *= 1.18
                    elif sh > 1.0:
                        sh *= 1.12
                rendered.append((b, sh))
            i += 1

        if not rendered:
            return None

        # Place children left-to-right with exact typographic breathing room & host-aware script anchoring!
        out_boxes: List[Box] = []
        cur_x = 0.0
        prev_sym = ""
        prev_block = False
        for b, sy in rendered:
            if b.is_space:
                cur_x += b.space_w
                prev_sym = " "
                prev_block = False
                continue

            is_sup = (not b.is_script) and (sy < -1.2)
            is_sub = (not b.is_script) and (sy > 1.0)
            eff_sy = sy
            if is_sup:
                # Anchor superscript bottom cleanly beside the host's upper-right shoulder!
                if out_boxes:
                    host = out_boxes[-1]
                    target_bot = min(-0.42 * self.base_fs, host.miny + 0.38 * host.h)
                else:
                    target_bot = -0.45 * self.base_fs
                eff_sy = target_bot - b.maxy
            elif is_sub:
                # Anchor subscript top just above baseline so its body drops unmistakably BELOW baseline!
                target_top = -0.14 * self.base_fs
                eff_sy = target_top - b.miny

            if out_boxes:
                gap = 2.4
                if b.is_script or is_sup or is_sub:
                    gap = 1.05  # crisp tight attachment via optical kerning!
                elif b.sym in WIDE_OPS or prev_sym in WIDE_OPS:
                    gap = 5.2
                elif b.sym in MED_OPS or prev_sym in MED_OPS:
                    gap = 3.4
                elif b.is_block or prev_block:
                    gap = 4.0
                elif prev_sym in (",", ":", ";"):
                    gap = 4.5
                if (b.is_script or is_sup or is_sub) and not prev_block and prev_sym != " ":
                    opt_x = _optical_x_target(out_boxes[-1], b, eff_sy, gap)
                    cur_x = opt_x + self.rng.uniform(-0.15, 0.20)
                else:
                    cur_x += gap + self.rng.uniform(-0.18, 0.25)
            bs = b.shifted(cur_x - b.minx, eff_sy)
            out_boxes.append(bs)
            cur_x = max(cur_x, bs.maxx)
            prev_sym = b.sym
            prev_block = b.is_block

        if not out_boxes:
            return None
        sts = [s for b in out_boxes for s in b.strokes]
        return Box(
            sts,
            min(b.minx for b in out_boxes), min(b.miny for b in out_boxes),
            max(cur_x, max(b.maxx for b in out_boxes)), max(b.maxy for b in out_boxes),
            sym=out_boxes[-1].sym if len(out_boxes) == 1 else "",
            is_block=any(b.is_block for b in out_boxes),
        )

    def render_node(self, node) -> Optional[Box]:
        if isinstance(node, Char):
            sym = _norm_char(node.c)
            if sym == " ":
                return Box([], 0, 0, 0, 0, is_space=True, space_w=5.5)
            return self._render_symbol(sym, node.fontsize)
        if isinstance(node, Vlist):
            return self._render_vlist(node)
        if isinstance(node, Hlist):
            return self._render_hlist(node)
        return None

    def render_matrix_env(self, env_kind: str, body: str, fs: float) -> Box:
        """Render \\begin{pmatrix|bmatrix|vmatrix|matrix|cases|aligned} ... \\end{...} with nested-env safety!"""
        raw_rows = [re.sub(r"^\s*\[[^\]]*\]", "", r).strip() for r in self._split_top_level(body.strip(), r"\\")]
        raw_rows = [r for r in raw_rows if r]
        grid: List[List[Optional[Box]]] = []
        max_cols = 0
        cell_fs = fs if env_kind == "aligned" else fs * 0.92
        for rr in raw_rows:
            cols = [c.strip() for c in self._split_top_level(rr, "&")]
            max_cols = max(max_cols, len(cols))
            row_boxes = [self.render_latex_fragment(c, cell_fs) if c else None for c in cols]
            grid.append(row_boxes)

        col_w = [4.0] * max_cols
        for row in grid:
            for ci, b in enumerate(row):
                if b is not None:
                    col_w[ci] = max(col_w[ci], b.w)

        col_gap = 6.0 if env_kind == "aligned" else (16.0 if env_kind == "cases" else 13.0)
        row_gap = 12.0 if env_kind in ("aligned", "cases") else 8.0
        placed: List[Box] = []
        cur_y = 0.0
        for row in grid:
            row_h_above = max((max(0.0, -b.miny) for b in row if b), default=fs * 0.6)
            row_h_below = max((max(0.0, b.maxy) for b in row if b), default=fs * 0.2)
            row_base = cur_y + row_h_above
            cur_x = 0.0
            for ci, b in enumerate(row):
                if b is not None:
                    if env_kind == "aligned":
                        # Right-align col 0 (LHS before &), left-align col 1+ (RHS after &)
                        dx = (cur_x + col_w[ci] - b.w - b.minx) if ci == 0 else (cur_x - b.minx)
                    elif env_kind == "cases":
                        dx = cur_x - b.minx
                    else:
                        dx = cur_x + 0.5 * (col_w[ci] - b.w) - b.minx
                    placed.append(b.shifted(dx, row_base))
                cur_x += col_w[ci] + col_gap
            cur_y = row_base + row_h_below + row_gap

        if not placed:
            return Box([], 0, -fs, fs, 0, is_block=True)
        g_minx = min(b.minx for b in placed)
        g_miny = min(b.miny for b in placed)
        g_maxx = max(b.maxx for b in placed)
        g_maxy = max(b.maxy for b in placed)
        # Vertically center matrices/cases on math axis; keep aligned top-anchored cleanly
        if env_kind != "aligned":
            dy_center = (-0.34 * fs) - 0.5 * (g_miny + g_maxy)
            placed = [b.shifted(0.0, dy_center) for b in placed]
            g_miny += dy_center; g_maxy += dy_center

        ld, rd = {
            "pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"),
            "matrix": ("", ""), "cases": ("{", ""), "aligned": ("", ""),
        }[env_kind]
        sts = [s for b in placed for s in b.strokes]
        minx, maxx = g_minx, g_maxx
        if ld:
            ls, lbb = _draw_tall_delimiter(ld, g_minx - 5.5, g_miny - 3.0, g_maxy + 3.0, self.page_idx, self.rng)
            sts.extend(ls)
            minx = min(minx, lbb[0])
        if rd:
            rs, rbb = _draw_tall_delimiter(rd, g_maxx + 5.5, g_miny - 3.0, g_maxy + 3.0, self.page_idx, self.rng)
            sts.extend(rs)
            maxx = max(maxx, rbb[2])
        return Box(sts, minx, g_miny - 3.0, maxx, g_maxy + 3.0, sym=ld or "", is_block=True)

    @staticmethod
    def _find_top_level(s: str, needle: str, is_word_cmd: bool = False) -> int:
        """Find `needle` ONLY at brace depth 0 so we never split inside \\frac{...}, \\sqrt{...}, \\sum_{...}, \\underbrace{...}!"""
        depth = 0
        i = 0
        n = len(s)
        m = len(needle)
        while i <= n - m:
            ch = s[i]
            if ch == "{" and (i == 0 or s[i - 1] != "\\"):
                depth += 1
                i += 1
                continue
            if ch == "}" and (i == 0 or s[i - 1] != "\\"):
                depth = max(0, depth - 1)
                i += 1
                continue
            if depth == 0 and s.startswith(needle, i):
                if not is_word_cmd or (i + m >= n or not s[i + m].isalpha()):
                    return i
            i += 1
        return -1

    @staticmethod
    def _extract_balanced_brace(s: str, start: int) -> Tuple[str, int]:
        assert s[start] == "{"
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
                depth += 1
            elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return s[start + 1:i], i + 1
        return s[start + 1:], len(s)

    @staticmethod
    def _find_matching_env(s: str, start: int) -> Optional[Tuple[str, str, int]]:
        """Stack-based parser for nested \\begin{env}...\\end{env} starting at index `start`."""
        m = re.match(r"\\begin\{([a-zA-Z*]+)\}", s[start:])
        if not m or m.group(1) not in SUPPORTED_ENVS:
            return None
        env_name = m.group(1)
        body_start = start + m.end()
        depth = 1
        pos = body_start
        tok_re = re.compile(r"\\(begin|end)\{([a-zA-Z*]+)\}")
        while depth > 0:
            tm = tok_re.search(s, pos)
            if not tm:
                return env_name, s[body_start:], len(s)
            if tm.group(1) == "begin":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return env_name, s[body_start:tm.start()], tm.end()
            pos = tm.end()
        return None

    @staticmethod
    def _split_top_level(body: str, sep: str) -> List[str]:
        """Split `body` by `sep` ('\\\\' or '&') ONLY at env-nesting depth 0 and brace depth 0!"""
        out: List[str] = []
        buf: List[str] = []
        i = 0
        n = len(body)
        brace_d = 0
        env_d = 0
        while i < n:
            if body.startswith(r"\begin{", i):
                env_d += 1
                buf.append(r"\begin{")
                i += 7
                continue
            if body.startswith(r"\end{", i):
                env_d = max(0, env_d - 1)
                buf.append(r"\end{")
                i += 5
                continue
            if body[i] == "{" and (i == 0 or body[i - 1] != "\\"):
                brace_d += 1
            elif body[i] == "}" and (i == 0 or body[i - 1] != "\\"):
                brace_d = max(0, brace_d - 1)
            if env_d == 0 and brace_d == 0 and body.startswith(sep, i):
                out.append("".join(buf))
                buf = []
                i += len(sep)
                continue
            buf.append(body[i])
            i += 1
        out.append("".join(buf))
        return out

    @staticmethod
    def _parse_delim_token(s: str, pos: int) -> Tuple[str, int]:
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if pos >= len(s):
            return "", pos
        for tok, norm in (
            (r"\langle", "<"), (r"\rangle", ">"), (r"\Vert", "‖"), (r"\|", "‖"),
            (r"\vert{}", "|"), (r"\vert", "|"), (r"\{", "{"), (r"\}", "}"),
            ("(", "("), (")", ")"), ("[", "["), ("]", "]"), ("|", "|"), (".", ""),
        ):
            if s.startswith(tok, pos):
                return norm, pos + len(tok)
        return s[pos], pos + 1

    @classmethod
    def _find_matching_left_right(cls, s: str, start: int) -> Optional[Tuple[str, str, str, int]]:
        """Find matching \\left<d1> ... \\right<d2> starting at `start` (respecting nesting)."""
        if not s.startswith(r"\left", start):
            return None
        ld, body_start = cls._parse_delim_token(s, start + 5)
        depth = 1
        pos = body_start
        tok_re = re.compile(r"\\(left|right)(?![a-zA-Z])")
        while depth > 0:
            tm = tok_re.search(s, pos)
            if not tm:
                return None
            if tm.group(1) == "left":
                depth += 1
                pos = tm.end()
            else:
                depth -= 1
                if depth == 0:
                    rd, after_rd = cls._parse_delim_token(s, tm.end())
                    return ld, s[body_start:tm.start()], rd, after_rd
                pos = tm.end()
        return None

    def _concat_boxes(self, parts: List[Box], gap: float = 3.5) -> Optional[Box]:
        if not parts:
            return None
        out: List[Box] = []
        cur_x = 0.0
        for p in parts:
            if out:
                cur_x += gap
            ps = p.shifted(cur_x - p.minx, 0.0)
            out.append(ps)
            cur_x = ps.maxx
        sts = [s for b in out for s in b.strokes]
        return Box(
            sts, min(b.minx for b in out), min(b.miny for b in out),
            max(b.maxx for b in out), max(b.maxy for b in out),
            is_block=any(b.is_block for b in out),
        )

    def _render_delimited(self, ld: str, inner_tex: str, rd: str, fs: float) -> Box:
        """Render \\left<ld> inner \\right<rd> (including optional \\middle|) with real stretching delimiters!"""
        # Split on top-level \middle| / \middle\vert if present
        mid_re = re.compile(r"\\middle\s*(?:\\vert\{\}|\\vert|\|)")
        segs = mid_re.split(inner_tex)
        seg_boxes = [self.render_latex_fragment(seg, fs) for seg in segs]
        seg_boxes = [b for b in seg_boxes if b is not None and b.strokes]
        if not seg_boxes:
            return Box([], 0, -fs, fs * 0.4, 0)
        g_miny = min(b.miny for b in seg_boxes)
        g_maxy = max(b.maxy for b in seg_boxes)
        tall = (g_maxy - g_miny) > fs * 1.38

        # Assemble inner segments (inserting stretching vertical bar between \middle| parts)
        cur_x = 0.0
        inner_sts: List[Dict[str, Any]] = []
        minx, maxx = 1e9, -1e9
        for si, sb in enumerate(seg_boxes):
            if si > 0:
                cur_x += 4.5
                ms, mbb = _draw_tall_delimiter("|", cur_x, g_miny - 2.0, g_maxy + 2.0, self.page_idx, self.rng)
                inner_sts.extend(ms)
                minx = min(minx, mbb[0]); maxx = max(maxx, mbb[2])
                cur_x = mbb[2] + 4.5
            sbs = sb.shifted(cur_x - sb.minx, 0.0)
            inner_sts.extend(sbs.strokes)
            minx = min(minx, sbs.minx); maxx = max(maxx, sbs.maxx)
            cur_x = sbs.maxx

        y_top, y_bot = g_miny - 2.5, g_maxy + 2.5
        out_sts = list(inner_sts)
        if ld:
            if tall:
                ls, lbb = _draw_tall_delimiter(ld, minx - 4.2, y_top, y_bot, self.page_idx, self.rng)
                out_sts.extend(ls)
                minx = min(minx, lbb[0]); g_miny = min(g_miny, lbb[1]); g_maxy = max(g_maxy, lbb[3])
            else:
                lb = self._render_symbol(ld, fs)
                lbs = lb.shifted(minx - lb.w - 1.5 - lb.minx, 0.0)
                out_sts.extend(lbs.strokes)
                minx = min(minx, lbs.minx); g_miny = min(g_miny, lbs.miny); g_maxy = max(g_maxy, lbs.maxy)
        if rd:
            if tall:
                rs, rbb = _draw_tall_delimiter(rd, maxx + 4.2, y_top, y_bot, self.page_idx, self.rng)
                out_sts.extend(rs)
                maxx = max(maxx, rbb[2]); g_miny = min(g_miny, rbb[1]); g_maxy = max(g_maxy, rbb[3])
            else:
                rb = self._render_symbol(rd, fs)
                rbs = rb.shifted(maxx + 1.5 - rb.minx, 0.0)
                out_sts.extend(rbs.strokes)
                maxx = max(maxx, rbs.maxx); g_miny = min(g_miny, rbs.miny); g_maxy = max(g_maxy, rbs.maxy)
        return Box(out_sts, minx, g_miny, maxx, g_maxy, is_block=tall)

    def _render_overbrace(self, expr_tex: str, sup_tex: str, fs: float) -> Box:
        eb = self.render_latex_fragment(expr_tex, fs)
        if eb is None or not eb.strokes:
            return Box([], 0, -fs, fs, 0, is_block=True)
        sb = self.render_latex_fragment(sup_tex, fs * 0.78) if sup_tex else None
        bx0, bx1 = eb.minx, eb.maxx
        bm = 0.5 * (bx0 + bx1)
        by = eb.miny - 3.5
        bm_j = bm + self.rng.uniform(-2.0, 2.0)
        by_l = by + self.rng.uniform(-0.8, 0.8)
        by_r = by + self.rng.uniform(-0.8, 0.8)
        cusp_y = by - self.rng.uniform(5.4, 6.8)
        arm_y_l = by - self.rng.uniform(2.4, 3.4)
        arm_y_r = by - self.rng.uniform(2.4, 3.4)
        left_b = [
            (bx0, by_l, 0.78), (bx0 + 4.5, arm_y_l, 0.98),
            (0.5 * (bx0 + bm_j), arm_y_l + self.rng.uniform(-0.6, 0.6), 1.02),
            (bm_j - 4.2, arm_y_l - 0.3, 1.02), (bm_j, cusp_y, 1.12),
        ]
        right_b = [
            (bm_j, cusp_y, 1.12), (bm_j + 4.2, arm_y_r - 0.3, 1.02),
            (0.5 * (bm_j + bx1), arm_y_r + self.rng.uniform(-0.6, 0.6), 1.02),
            (bx1 - 4.5, arm_y_r, 0.98), (bx1, by_r, 0.78),
        ]
        sts = list(eb.strokes) + [
            {"page": self.page_idx, "pts": left_b, "width": 0.52},
            {"page": self.page_idx, "pts": right_b, "width": 0.52},
        ]
        minx, miny, maxx, maxy = eb.minx, cusp_y - 1.0, eb.maxx, eb.maxy
        if sb and sb.strokes:
            sb_s = sb.shifted(bm - 0.5 * (sb.minx + sb.maxx), (cusp_y - 3.2) - sb.maxy)
            sts.extend(sb_s.strokes)
            minx = min(minx, sb_s.minx); maxx = max(maxx, sb_s.maxx); miny = min(miny, sb_s.miny)
        return Box(sts, minx, miny, maxx, maxy, is_block=True)

    def _render_cfrac(self, num_tex: str, den_tex: str, fs: float) -> Box:
        """Render \\cfrac at display size (never shrinking 5-level continued fractions to dust!)."""
        sub_fs = max(fs * 0.90, 9.5)
        num = self.render_latex_fragment(num_tex, sub_fs)
        den = self.render_latex_fragment(den_tex, sub_fs)
        if not num or not den:
            return num or den or Box([], 0, -fs, fs, 0)
        bar_y = -0.34 * fs
        frac_w = max(num.w, den.w, 12.0) + 7.0
        cx = 0.5 * frac_w
        num_s = num.shifted(cx - 0.5 * (num.minx + num.maxx), (bar_y - 4.0) - num.maxy)
        den_s = den.shifted(cx - 0.5 * (den.minx + den.maxx), (bar_y + 4.6) - den.miny)
        bar_st = {"page": self.page_idx, "pts": synthesize_hand_rule(0.0, bar_y, frac_w, bar_y, self.rng), "width": 0.58}
        return Box(
            num_s.strokes + [bar_st] + den_s.strokes,
            min(0.0, num_s.minx, den_s.minx), min(num_s.miny, bar_y - 2.0),
            max(frac_w, num_s.maxx, den_s.maxx), max(den_s.maxy, bar_y + 2.0),
            sym="/", is_block=True,
        )

    def _render_binom(self, top_tex: str, bot_tex: str, fs: float) -> Box:
        sub_fs = fs * 0.86
        tb = self.render_latex_fragment(top_tex, sub_fs)
        bb = self.render_latex_fragment(bot_tex, sub_fs)
        if not tb or not bb:
            return tb or bb or Box([], 0, -fs, fs, 0)
        w = max(tb.w, bb.w, 8.0)
        cx = 0.5 * w
        ym = -0.34 * fs
        ts = tb.shifted(cx - 0.5 * (tb.minx + tb.maxx), (ym - 2.5) - tb.maxy)
        bs = bb.shifted(cx - 0.5 * (bb.minx + bb.maxx), (ym + 2.5) - bb.miny)
        y_top, y_bot = ts.miny - 2.0, bs.maxy + 2.0
        ls, lbb = _draw_tall_delimiter("(", min(ts.minx, bs.minx) - 4.2, y_top, y_bot, self.page_idx, self.rng)
        rs, rbb = _draw_tall_delimiter(")", max(ts.maxx, bs.maxx) + 4.2, y_top, y_bot, self.page_idx, self.rng)
        return Box(ts.strokes + bs.strokes + ls + rs, lbb[0], y_top, rbb[2], y_bot, is_block=True)

    def _render_xrightarrow(self, label_tex: str, fs: float) -> Box:
        lb = self.render_latex_fragment(label_tex, fs * 0.72) if label_tex.strip() else None
        aw = max(18.0, (lb.w + 10.0) if lb else 18.0)
        ay = -0.34 * fs
        shaft = synthesize_hand_rule(0.0, ay, aw, ay, self.rng)
        head = [(aw - 3.6, ay - 2.5, 0.88), (aw, ay, 1.05), (aw - 3.6, ay + 2.5, 0.88)]
        sts = [{"page": self.page_idx, "pts": shaft, "width": 0.54}, {"page": self.page_idx, "pts": head, "width": 0.54}]
        minx, miny, maxx, maxy = 0.0, ay - 3.0, aw, ay + 3.0
        if lb and lb.strokes:
            ls = lb.shifted(0.5 * aw - 0.5 * (lb.minx + lb.maxx), (ay - 3.6) - lb.maxy)
            sts.extend(ls.strokes)
            minx = min(minx, ls.minx); miny = min(miny, ls.miny); maxx = max(maxx, ls.maxx)
        return Box(sts, minx, miny, maxx, maxy, sym="→", is_block=True)

    def _render_slashed(self, inner_tex: str, fs: float) -> Box:
        """General Feynman slash \\not{X} for ANY symbol (\\partial, D, k, q, p, ...)."""
        ib = self.render_latex_fragment(inner_tex, fs)
        if not ib or not ib.strokes:
            return Box([], 0, -fs, fs * 0.5, 0)
        sl = _organic_segment(ib.minx - 1.4, ib.maxy + 1.4, ib.maxx + 1.6, ib.miny - 1.4, self.rng, bow_amp=0.45, wob_amp=0.18, n_pts=5)
        sts = list(ib.strokes) + [{"page": self.page_idx, "pts": sl, "width": 0.52}]
        return Box(sts, ib.minx - 1.4, ib.miny - 1.4, ib.maxx + 1.6, ib.maxy + 1.4, sym=ib.sym)

    def _render_bigop_substack(self, op_cmd: str, sub_body: str, sup_tex: str, fs: float) -> Box:
        """Render \\sum_{\\substack{r1 \\\\ r2 \\\\ ...}} or \\prod_{\\substack{...}} as a true centered multi-row stack!"""
        op_sym = "∑" if op_cmd == r"\sum" else "∏"
        op_b = self._render_symbol(op_sym, fs * 1.15)
        rows = [r.strip() for r in self._split_top_level(sub_body, r"\\") if r.strip()]
        row_boxes = [self.render_latex_fragment(r, fs * 0.68) for r in rows]
        row_boxes = [b for b in row_boxes if b is not None and b.strokes]
        sup_b = self.render_latex_fragment(sup_tex, fs * 0.72) if sup_tex.strip() else None

        max_w = max([op_b.w] + [b.w for b in row_boxes] + ([sup_b.w] if sup_b and sup_b.strokes else []))
        cx = 0.5 * max_w
        placed: List[Box] = [op_b.shifted(cx - 0.5 * (op_b.minx + op_b.maxx), 0.0)]
        if sup_b and sup_b.strokes:
            placed.append(sup_b.shifted(cx - 0.5 * (sup_b.minx + sup_b.maxx), (placed[0].miny - 2.6) - sup_b.maxy))
        cur_y = placed[0].maxy + 2.8
        for rb in row_boxes:
            rbs = rb.shifted(cx - 0.5 * (rb.minx + rb.maxx), cur_y - rb.miny)
            placed.append(rbs)
            cur_y = rbs.maxy + 2.2
        sts = [s for b in placed for s in b.strokes]
        return Box(
            sts, min(b.minx for b in placed), min(b.miny for b in placed),
            max(b.maxx for b in placed), max(b.maxy for b in placed),
            sym=op_sym, is_block=True,
        )

    def _render_text_box(self, text: str, fs: float) -> Box:
        """
        Dedicated English/prose TextBox renderer for \\text{...}:
        Preserves authentic word spaces, tight within-word kerning, and uses a clean straight
        hand-drawn capital 'L' (never calligraphic ℒ!) for plain English words like 'Loss', 'Lemma'.
        """
        if not text:
            return Box([], 0, -fs * 0.6, 0, 0)
        lead_sp = text.startswith(" ")
        trail_sp = text.endswith(" ")
        words = text.strip().split()
        word_gap = max(4.2, fs * 0.42)
        cur_x = word_gap * 0.6 if lead_sp else 0.0
        out_boxes: List[Box] = []

        for wi, word in enumerate(words):
            if wi > 0:
                cur_x += word_gap + self.rng.uniform(-0.3, 0.4)
            i = 0
            while i < len(word):
                # Greedily fuse the user's real 10x English ligatures (ing, the, and, ion, for, mod, th, he, in, er, ...)
                matched_lig = None
                for lig in self.english_ligatures:
                    if word.startswith(lig, i):
                        matched_lig = lig
                        break
                if matched_lig is not None:
                    cb = self._render_ligature(matched_lig, fs)
                    step = len(matched_lig)
                else:
                    ch = word[i]
                    step = 1
                    # Plain English capital 'L' (avoid calligraphic Laplace ℒ in prose!)
                    if ch == "L" and len(word) >= 2 and any(c.islower() for c in word):
                        h = fs * 0.82
                        w = fs * 0.48
                        v_st = _organic_segment(0.0, -h, self.rng.uniform(-0.4, 0.4), 0.0, self.rng, bow_amp=0.45, wob_amp=0.18, n_pts=6)
                        h_st = _organic_segment(v_st[-1][0], v_st[-1][1], w, self.rng.uniform(-0.4, 0.4), self.rng, bow_amp=0.35, wob_amp=0.15, n_pts=5)
                        cb = Box(
                            [{"page": self.page_idx, "pts": v_st, "width": 0.54}, {"page": self.page_idx, "pts": h_st, "width": 0.54}],
                            min(p[0] for p in v_st + h_st), -h, max(p[0] for p in v_st + h_st), max(p[1] for p in v_st + h_st), sym="L",
                        )
                    else:
                        cb = self._render_symbol(ch, fs)
                if out_boxes and i > 0:
                    cur_x += 1.45 + self.rng.uniform(-0.18, 0.22)
                bs = cb.shifted(cur_x - cb.minx, 0.0)
                out_boxes.append(bs)
                cur_x = bs.maxx
                i += step

        if not out_boxes:
            return Box([], 0, -fs * 0.5, cur_x, 0)
        if trail_sp:
            cur_x += word_gap * 0.75
        sts = [s for b in out_boxes for s in b.strokes]
        return Box(
            sts,
            min(b.minx for b in out_boxes), min(b.miny for b in out_boxes),
            max(cur_x, max(b.maxx for b in out_boxes)), max(b.maxy for b in out_boxes),
        )

    def _render_underbrace(self, expr_tex: str, sub_tex: str, fs: float) -> Box:
        eb = self.render_latex_fragment(expr_tex, fs)
        if eb is None or not eb.strokes:
            return Box([], 0, -fs, fs, 0, is_block=True)
        sb = self.render_latex_fragment(sub_tex, fs * 0.78) if sub_tex else None
        bx0, bx1 = eb.minx, eb.maxx
        bm = 0.5 * (bx0 + bx1)
        by = eb.maxy + 3.5
        # 2-stroke organic hand-drawn horizontal underbrace meeting at a sharp downward cusp!
        bm_j = bm + self.rng.uniform(-2.0, 2.0)
        by_l = by + self.rng.uniform(-0.8, 0.8)
        by_r = by + self.rng.uniform(-0.8, 0.8)
        cusp_y = by + self.rng.uniform(5.4, 6.8)
        arm_y_l = by + self.rng.uniform(2.4, 3.4)
        arm_y_r = by + self.rng.uniform(2.4, 3.4)
        left_b = [
            (bx0, by_l, 0.78),
            (bx0 + 4.5, arm_y_l, 0.98),
            (0.5 * (bx0 + bm_j), arm_y_l + self.rng.uniform(-0.6, 0.6), 1.02),
            (bm_j - 4.2, arm_y_l + 0.3, 1.02),
            (bm_j, cusp_y, 1.12),
        ]
        right_b = [
            (bm_j, cusp_y, 1.12),
            (bm_j + 4.2, arm_y_r + 0.3, 1.02),
            (0.5 * (bm_j + bx1), arm_y_r + self.rng.uniform(-0.6, 0.6), 1.02),
            (bx1 - 4.5, arm_y_r, 0.98),
            (bx1, by_r, 0.78),
        ]
        sts = list(eb.strokes) + [
            {"page": self.page_idx, "pts": left_b, "width": 0.52},
            {"page": self.page_idx, "pts": right_b, "width": 0.52},
        ]
        minx, miny, maxx, maxy = eb.minx, eb.miny, eb.maxx, by + 6.5
        if sb and sb.strokes:
            sb_s = sb.shifted(bm - 0.5 * (sb.minx + sb.maxx), (by + 9.0) - sb.miny)
            sts.extend(sb_s.strokes)
            minx = min(minx, sb_s.minx); maxx = max(maxx, sb_s.maxx); maxy = max(maxy, sb_s.maxy)
        return Box(sts, minx, miny, maxx, maxy, is_block=True)

    def render_latex_fragment(self, latex: str, fs: float) -> Optional[Box]:
        latex = latex.strip().strip("$")
        if not latex:
            return None

        # Normalize amsmath/amssymb commands that matplotlib._mathtext lacks
        # Normalize amsmath/amssymb commands that matplotlib._mathtext lacks
        latex = re.sub(r"\\operatorname\{([^}]*)\}", r"\\mathrm{\1}", latex)
        latex = re.sub(r"\\pmod\s*\{([^}]*)\}", r"\\,(\\text{mod } \1)", latex)
        latex = re.sub(r"\\pmod\s+([a-zA-Z0-9])", r"\\,(\\text{mod } \1)", latex)
        for src_cmd, dst_cmd in (
            (r"\implies", r"\Rightarrow"),
            (r"\iff", r"\Leftrightarrow"),
            (r"\longrightarrow", r"\rightarrow"),
            (r"\Box", "□"),
            (r"\therefore", "∴"),
            (r"\because", "∵"),
            (r"\displaystyle", ""),
            (r"\bigl", ""), (r"\bigr", ""), (r"\Bigl", ""), (r"\Bigr", ""),
            (r"\Big", ""), (r"\big", ""), (r"\bigg", ""), (r"\Bigg", ""),
        ):
            latex = latex.replace(src_cmd, dst_cmd)

        # 0. Real multi-row \sum_{\substack{...}} / \prod_{\substack{...}} at brace depth 0!
        m_sub_op = re.search(r"(\\sum|\\prod)\s*_\s*\{\s*\\substack\s*\{", latex)
        if m_sub_op and self._find_top_level(latex, m_sub_op.group(1), is_word_cmd=True) == m_sub_op.start():
            outer_b_start = latex.find("{", m_sub_op.start())
            inner_b_start = latex.find("{", m_sub_op.end() - 1)
            sub_body, after_inner = self._extract_balanced_brace(latex, inner_b_start)
            _, after_outer = self._extract_balanced_brace(latex, outer_b_start)
            sup_tex = ""
            rest_pos = after_outer
            m_sup = re.match(r"\s*\^\s*(\{[^}]*\}|[a-zA-Z0-9])", latex[after_outer:])
            if m_sup:
                sup_tex = m_sup.group(1).strip("{}")
                rest_pos = after_outer + m_sup.end()
            parts = []
            if latex[:m_sub_op.start()].strip():
                pb = self.render_latex_fragment(latex[:m_sub_op.start()], fs)
                if pb:
                    parts.append(pb)
            parts.append(self._render_bigop_substack(m_sub_op.group(1), sub_body, sup_tex, fs))
            if latex[rest_pos:].strip():
                pb = self.render_latex_fragment(latex[rest_pos:], fs)
                if pb:
                    parts.append(pb)
            return self._concat_boxes(parts, gap=4.0)
        # Fallback for any remaining inline \substack
        latex = re.sub(r"\\substack\{([^}]*)\}", lambda m: m.group(1).replace(r"\\", r",\,"), latex)

        # 1. Nested-safe stack-based \begin{env}...\end{env} at brace depth 0!
        b_idx = self._find_top_level(latex, r"\begin{")
        if b_idx >= 0:
            found = self._find_matching_env(latex, b_idx)
            if found is not None:
                env_name, env_body, env_end = found
                parts: List[Box] = []
                if latex[:b_idx].strip():
                    pb = self.render_latex_fragment(latex[:b_idx], fs)
                    if pb:
                        parts.append(pb)
                parts.append(self.render_matrix_env(env_name, env_body, fs))
                if latex[env_end:].strip():
                    pb = self.render_latex_fragment(latex[env_end:], fs)
                    if pb:
                        parts.append(pb)
                return self._concat_boxes(parts, gap=4.0)

        # 2. \overbrace{expr}^{sup} and \underbrace{expr}_{sub} at brace depth 0 (BEFORE \left so \left inside overbrace stays intact!)
        for macro_name, is_over in ((r"\overbrace", True), (r"\underbrace", False)):
            m_idx = self._find_top_level(latex, macro_name, is_word_cmd=True)
            if m_idx >= 0:
                p_brace = latex.find("{", m_idx)
                if p_brace >= 0:
                    expr_tex, after_expr = self._extract_balanced_brace(latex, p_brace)
                    lbl_tex = ""
                    rest_pos = after_expr
                    op_ch = r"\^" if is_over else "_"
                    m_lbl = re.match(rf"\s*{op_ch}\s*\{{", latex[after_expr:])
                    if m_lbl:
                        lbl_tex, rest_pos = self._extract_balanced_brace(latex, after_expr + m_lbl.end() - 1)
                    parts = []
                    if latex[:m_idx].strip():
                        pb = self.render_latex_fragment(latex[:m_idx], fs)
                        if pb:
                            parts.append(pb)
                    parts.append(self._render_overbrace(expr_tex, lbl_tex, fs) if is_over else self._render_underbrace(expr_tex, lbl_tex, fs))
                    if latex[rest_pos:].strip():
                        pb = self.render_latex_fragment(latex[rest_pos:], fs)
                        if pb:
                            parts.append(pb)
                    return self._concat_boxes(parts, gap=4.2)

        # 3. Real stretching \left<d1> ... [\middle| ...] \right<d2> delimiters at brace depth 0!
        lr_idx = self._find_top_level(latex, r"\left", is_word_cmd=True)
        if lr_idx >= 0:
            found_lr = self._find_matching_left_right(latex, lr_idx)
            if found_lr is not None:
                ld, inner_tex, rd, after_rd = found_lr
                parts = []
                if latex[:lr_idx].strip():
                    pb = self.render_latex_fragment(latex[:lr_idx], fs)
                    if pb:
                        parts.append(pb)
                db = self._render_delimited(ld, inner_tex, rd, fs)
                rest = latex[after_rd:]
                m_sup = re.match(r"^\s*\^\s*(\{[^}]*\}|[a-zA-Z0-9])", rest)
                if m_sup:
                    sup_tex = m_sup.group(1).strip("{}")
                    sb = self.render_latex_fragment(sup_tex, fs * 0.72)
                    if sb and sb.strokes:
                        sbs = sb.shifted(db.maxx + 1.2 - sb.minx, (db.miny + 2.5) - sb.miny)
                        db = Box(db.strokes + sbs.strokes, db.minx, min(db.miny, sbs.miny), max(db.maxx, sbs.maxx), max(db.maxy, sbs.maxy), is_block=True)
                    after_rd += m_sup.end()
                parts.append(db)
                if latex[after_rd:].strip():
                    pb = self.render_latex_fragment(latex[after_rd:], fs)
                    if pb:
                        parts.append(pb)
                return self._concat_boxes(parts, gap=2.6)

        # 4. Display-size \cfrac{num}{den} at brace depth 0!
        cf_idx = self._find_top_level(latex, r"\cfrac", is_word_cmd=True)
        if cf_idx >= 0:
            p1 = latex.find("{", cf_idx)
            if p1 >= 0:
                num_tex, a1 = self._extract_balanced_brace(latex, p1)
                p2 = latex.find("{", a1)
                if p2 >= 0:
                    den_tex, a2 = self._extract_balanced_brace(latex, p2)
                    parts = []
                    if latex[:cf_idx].strip():
                        pb = self.render_latex_fragment(latex[:cf_idx], fs)
                        if pb:
                            parts.append(pb)
                    parts.append(self._render_cfrac(num_tex, den_tex, fs))
                    if latex[a2:].strip():
                        pb = self.render_latex_fragment(latex[a2:], fs)
                        if pb:
                            parts.append(pb)
                    return self._concat_boxes(parts, gap=3.2)

        # 5. \binom{n}{k} at brace depth 0 (and convert any inner \binom inside subscripts/fractions cleanly)
        bn_idx = self._find_top_level(latex, r"\binom", is_word_cmd=True)
        if bn_idx >= 0:
            p1 = latex.find("{", bn_idx)
            if p1 >= 0:
                top_tex, a1 = self._extract_balanced_brace(latex, p1)
                p2 = latex.find("{", a1)
                if p2 >= 0:
                    bot_tex, a2 = self._extract_balanced_brace(latex, p2)
                    parts = []
                    if latex[:bn_idx].strip():
                        pb = self.render_latex_fragment(latex[:bn_idx], fs)
                        if pb:
                            parts.append(pb)
                    parts.append(self._render_binom(top_tex, bot_tex, fs))
                    if latex[a2:].strip():
                        pb = self.render_latex_fragment(latex[a2:], fs)
                        if pb:
                            parts.append(pb)
                    return self._concat_boxes(parts, gap=3.0)

        # 6. \xrightarrow{label} at brace depth 0
        xr_idx = self._find_top_level(latex, r"\xrightarrow", is_word_cmd=True)
        if xr_idx >= 0:
            p1 = latex.find("{", xr_idx)
            if p1 >= 0:
                lbl_tex, a1 = self._extract_balanced_brace(latex, p1)
                parts = []
                if latex[:xr_idx].strip():
                    pb = self.render_latex_fragment(latex[:xr_idx], fs)
                    if pb:
                        parts.append(pb)
                parts.append(self._render_xrightarrow(lbl_tex, fs))
                if latex[a1:].strip():
                    pb = self.render_latex_fragment(latex[a1:], fs)
                    if pb:
                        parts.append(pb)
                return self._concat_boxes(parts, gap=4.0)

        # 7. General Feynman slash \not{X} / \not X at brace depth 0 (and inner \not inside \frac -> PUA)
        n_idx = self._find_top_level(latex, r"\not", is_word_cmd=True)
        if n_idx >= 0:
            m_not = re.match(r"\\not(?:\{([^}]*)\}|\s*(\\[a-zA-Z]+|[a-zA-Z]))", latex[n_idx:])
            if m_not:
                inner_not = m_not.group(1) or m_not.group(2)
                parts = []
                if latex[:n_idx].strip():
                    pb = self.render_latex_fragment(latex[:n_idx], fs)
                    if pb:
                        parts.append(pb)
                parts.append(self._render_slashed(inner_not, fs))
                if latex[n_idx + m_not.end():].strip():
                    pb = self.render_latex_fragment(latex[n_idx + m_not.end():], fs)
                    if pb:
                        parts.append(pb)
                return self._concat_boxes(parts, gap=1.8)

        # 7b. Dedicated English/prose \text{...} at brace depth 0 (preserves real word spaces & straight 'L'!)
        tx_idx = self._find_top_level(latex, r"\text", is_word_cmd=True)
        if tx_idx >= 0:
            p1 = latex.find("{", tx_idx)
            if p1 >= 0:
                txt_body, a1 = self._extract_balanced_brace(latex, p1)
                parts = []
                if latex[:tx_idx].strip():
                    pb = self.render_latex_fragment(latex[:tx_idx], fs)
                    if pb:
                        parts.append(pb)
                parts.append(self._render_text_box(txt_body, fs))
                if latex[a1:].strip():
                    pb = self.render_latex_fragment(latex[a1:], fs)
                    if pb:
                        parts.append(pb)
                return self._concat_boxes(parts, gap=1.8)

        # 8. If \frac{num}{den} contains inner \left, \not, or \begin, render top-level \frac recursively so inner macros work!
        fr_idx = self._find_top_level(latex, r"\frac", is_word_cmd=True)
        if fr_idx >= 0 and any(tok in latex[fr_idx:] for tok in (r"\left", r"\not", r"\begin{", r"\binom", r"\cfrac")):
            p1 = latex.find("{", fr_idx)
            if p1 >= 0:
                num_tex, a1 = self._extract_balanced_brace(latex, p1)
                p2 = latex.find("{", a1)
                if p2 >= 0:
                    den_tex, a2 = self._extract_balanced_brace(latex, p2)
                    parts = []
                    if latex[:fr_idx].strip():
                        pb = self.render_latex_fragment(latex[:fr_idx], fs)
                        if pb:
                            parts.append(pb)
                    parts.append(self._render_cfrac(num_tex, den_tex, fs * 0.94))
                    if latex[a2:].strip():
                        pb = self.render_latex_fragment(latex[a2:], fs)
                        if pb:
                            parts.append(pb)
                    return self._concat_boxes(parts, gap=3.2)

        # Clean remaining inner \text/\left/\right/\middle/\vert/\not inside deep matplotlib groups
        latex = re.sub(r"\\text\{([^}]*)\}", lambda m: r"\mathrm{" + re.sub(r"\s+", r"\\,", m.group(1).strip()) + "}", latex)
        latex = re.sub(r"\\not(?:\{([^}]*)\}|\s*(\\[a-zA-Z]+|[a-zA-Z]))", lambda m: "\ue0f0" if (m.group(1) or m.group(2)) == r"\partial" else (m.group(1) or m.group(2)), latex)
        latex = latex.replace(r"\middle|", "|").replace(r"\middle\vert{}", "|").replace(r"\middle\vert", "|")
        latex = latex.replace(r"\vert{}", "|").replace(r"\vert", "|")
        latex = re.sub(r"\\(left|right)(?![a-zA-Z])\.?", "", latex)

        root = _mt_parser.parse(f"${latex}$", _mt_fonts, fs, dpi=72)
        return self.render_node(root)


def layout_latex_line_texbox(
    latex: str,
    start_x: float,
    baseline_y: float,
    bank,
    rng: random.Random,
    fontsize: float = 13.5,
    max_width: float = 475.0,
    box_final: bool = False,
    page_idx: int = 0,
):
    """
    Top-level driver: renders `latex` via recursive TeX-Box AST, applies subtle natural baseline
    wave & right-margin auto-fit guard, and returns `(strokes, (minx, miny, maxx, maxy), height)`.
    """
    engine = TeXBoxRenderer(bank, rng=rng, page_idx=page_idx, base_fs=fontsize)
    b = engine.render_latex_fragment(latex, fontsize)
    if b is None or not b.strokes:
        return [], (start_x, baseline_y - fontsize, start_x, baseline_y), fontsize

    # Shift to page coordinates (start_x, baseline_y)
    b = b.shifted(start_x - b.minx, baseline_y)
    all_strokes = list(b.strokes)
    minx, miny, maxx, maxy = b.minx, b.miny, b.maxx, b.maxy

    # Apply correlated low-frequency human wrist-drift field across the line (preserves 2D vertical alignments!)
    slope = rng.uniform(-0.0045, 0.0038)
    w1_a = rng.uniform(0.6, 1.35)
    w1_p = rng.uniform(0.0, 2.0 * math.pi)
    w2_a = rng.uniform(0.35, 0.85)
    w2_p = rng.uniform(0.0, 2.0 * math.pi)

    def _drift_y(x_pos: float) -> float:
        dx = x_pos - start_x
        return dx * slope + w1_a * math.sin(dx / 95.0 + w1_p) + w2_a * math.sin(dx / 210.0 + w2_p)

    drifted = []
    for st in all_strokes:
        if "raw_bezier" in st:
            ox, oy, cmds = st["raw_bezier"]
            drifted.append({**st, "raw_bezier": (ox, oy + _drift_y(ox), cmds)})
        else:
            drifted.append({**st, "pts": [(x, y + _drift_y(x), w) for x, y, w in st["pts"]]})
    all_strokes = drifted

    if box_final and minx < maxx:
        for pts in synthesize_answer_box(minx, miny, maxx, maxy, rng):
            all_strokes.append({"page": page_idx, "pts": pts, "width": 0.56})
            minx = min(minx, min(p[0] for p in pts))
            maxx = max(maxx, max(p[0] for p in pts))
            miny = min(miny, min(p[1] for p in pts))
            maxy = max(maxy, max(p[1] for p in pts))

    # Right-margin auto-fit guard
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

    return all_strokes, (minx, miny, maxx, maxy), maxy - miny
