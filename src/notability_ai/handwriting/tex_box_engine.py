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
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from matplotlib._mathtext import (
    Accent,
    AutoHeightChar,
    Char,
    Glue,
    Hbox,
    HCentered,
    Hlist,
    Kern,
    Parser,
    Rule,
    StixFonts,
    Vbox,
    Vlist,
)
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import LoadFlags

from notability_ai.handwriting import engine_knobs
from notability_ai.handwriting.layout_apply import apply as _apply_layout
from notability_ai.handwriting.stroke_hooks import apply as _apply_hooks

from .strokes import (
    ink_bbox,
    sample_bezier_stroke_arclen,
    scale_stroke_xy,
    shift_stroke_xy,
    synthesize_answer_box,
    synthesize_hand_rule,
)

_mt_parser = Parser()
_mt_fonts = StixFonts(FontProperties(size=18.0), LoadFlags.NO_HINTING)
FRAC_MIN_COVER = 0.85  # a knob-fitted fraction bar never spans less than this share of its widest num/den
SCRIPT_HOST_FS = 0.85  # an hlist whose glyphs are below this share of the base size is itself a script


def math_axis(fs: float) -> float:
    """Height of the math axis above the baseline (knob math_axis, a share of the font size)."""
    return engine_knobs.current().math_axis * fs


WIDE_OPS = {
    "=",
    "⇒",
    "⇔",
    "→",
    "≤",
    "≥",
    "≠",
    "<",
    ">",
    "≈",
    "≡",
    "∝",
    "∈",
    "∉",
    "⊂",
    "⊆",
    "∪",
    "∩",
    "≪",
    "≫",
    "≻",
    "≺",
    "⪰",
    "⪯",
    "≅",
    "≃",
    "⊥",
    "∥",
}
MED_OPS = {"+", "-", "±", "−", "×", "·", "⋅", "⊗", "⊕", "∖", "∘", "⋆", "∧", "⌣"}
ACCENT_NAMES = {
    r"\combiningrightarrowabove",
    r"\vec",
    "\u20d7",
    r"\hat",
    r"\bar",
    r"\overline",
    r"\dot",
    r"\ddot",
    r"\tilde",
    r"\circumflexaccent",
    r"\combiningcircumflexaccent",
    r"\combiningtilde",
    r"\combiningoverline",
    r"\combiningdotabove",
    r"\combiningdiaeresis",
    "^",
    "~",
    "¯",
    "˙",
    "¨",
    "\u0302",
    "\u0303",
    "\u0304",
    "\u0307",
}
CHAR_CMD_MAP = {
    r"\pm": "±",
    r"\mp": "±",
    r"\times": "×",
    r"\cdot": "·",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\equiv": "≡",
    r"\propto": "∝",
    r"\in": "∈",
    r"\notin": "∉",
    r"\subset": "⊂",
    r"\subseteq": "⊆",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\setminus": "∖",
    r"\emptyset": "∅",
    r"\varnothing": "∅",
    r"\forall": "∀",
    r"\exists": "∃",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\sim": "~",
    r"\cong": "≅",
    r"\simeq": "≃",
    r"\ll": "≪",
    r"\gg": "≫",
    r"\succ": "≻",
    r"\prec": "≺",
    r"\succeq": "⪰",
    r"\preceq": "⪯",
    r"\otimes": "⊗",
    r"\oplus": "⊕",
    r"\bigotimes": "⊗",
    r"\bigoplus": "⊕",
    r"\circ": "∘",
    r"\star": "⋆",
    r"\mid": "|",
    r"\to": "→",
    r"\rightarrow": "→",
    r"\longrightarrow": "→",
    r"\Rightarrow": "⇒",
    r"\implies": "⇒",
    r"\Leftrightarrow": "⇔",
    r"\iff": "⇔",
    r"\infty": "∞",
    r"\Box": "□",
    r"\therefore": "∴",
    r"\because": "∵",
    r"\int": "∫",
    r"\iint": "∬",
    r"\oint": "∮",
    r"\sum": "∑",
    r"\prod": "∏",
    r"\partial": "∂",
    r"\nabla": "∇",
    r"\hbar": "ħ",
    r"\ell": "l",
    r"\prime": "'",
    r"\wp": "℘",
    r"\dagger": "†",
    r"\wedge": "∧",
    r"\smile": "⌣",
    r"\dots": "…",
    r"\ldots": "…",
    r"\cdots": "⋯",
    r"\ddots": "⋱",
    r"\vdots": "⋮",
    r"\middle": "|",
    r"\langle": "<",
    r"\rangle": ">",
    r"\Vert": "‖",
    r"\|": "‖",
    r"\vert": "|",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\vartheta": "θ",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Delta": "Δ",
    r"\Gamma": "Γ",
    r"\Lambda": "Λ",
    r"\Omega": "Ω",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Sigma": "Σ",
    r"\Pi": "Π",
    r"\Theta": "Θ",
    r"\combiningrightarrowabove": "\u20d7",
    r"\circumflexaccent": "^",
    r"\combiningcircumflexaccent": "^",
    "\u0302": "^",
    r"\combiningtilde": "~",
    "\u0303": "~",
    r"\combiningoverline": "¯",
    "\u0304": "¯",
    r"\combiningdotabove": "˙",
    "\u0307": "˙",
    r"\combiningdiaeresis": "¨",
    r"\{": "{",
    r"\}": "}",
    r"\ ": " ",
    r"\,": " ",
    r"\;": " ",
    r"\quad": "  ",
    r"\qquad": "   ",
}

SUPPORTED_ENVS = {"pmatrix", "bmatrix", "vmatrix", "matrix", "cases", "aligned"}


@dataclass
class Box:
    """Rendered 2D handwritten rigid box in local coordinates (origin y=0 is baseline)."""

    strokes: list[dict[str, Any]]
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
            return Box(
                [],
                self.minx + dx,
                self.miny + dy,
                self.maxx + dx,
                self.maxy + dy,
                sym=self.sym,
                is_block=self.is_block,
                is_space=True,
                space_w=self.space_w,
                is_script=self.is_script,
            )
        sts = [shift_stroke_xy(s, dx, dy) for s in self.strokes]
        return Box(sts, self.minx + dx, self.miny + dy, self.maxx + dx, self.maxy + dy, sym=self.sym, is_block=self.is_block, is_script=self.is_script)

    def scaled(self, sf: float, ax: float, ay: float) -> "Box":
        """Uniform scale about (ax, ay): strokes (lossless) and extents."""
        sts = [scale_stroke_xy(s, sf, ax, ay) for s in self.strokes]
        return Box(
            sts,
            ax + (self.minx - ax) * sf,
            ay + (self.miny - ay) * sf,
            ax + (self.maxx - ax) * sf,
            ay + (self.maxy - ay) * sf,
            sym=self.sym,
            is_block=self.is_block,
            is_script=self.is_script,
        )


def _norm_char(c: str) -> str:
    return CHAR_CMD_MAP.get(c, c)


def _is_sqrt_node(node) -> bool:
    if isinstance(node, AutoHeightChar):
        return any(isinstance(ch, Char) and ch.c in ("√", r"\sqrt") for ch in getattr(node, "children", []))
    if isinstance(node, Char) and node.c in ("√", r"\sqrt"):
        return True
    return False


def _is_accent_box(node) -> str | None:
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


def _wild_free_vlist(node: Vlist) -> bool:
    """A fraction ([above..., Rule, below...]) or an accent over a base: no wild glyphs inside (knob wild_ctx).
    Spacing boxes (Kern, Glue, empty Hbox / Vbox) do not count."""
    vis = [ch for ch in node.children if not isinstance(ch, (Kern, Glue)) and type(ch) not in (Hbox, Vbox)]
    rules = [i for i, ch in enumerate(vis) if isinstance(ch, Rule)]
    if len(rules) == 1 and 0 < rules[0] < len(vis) - 1:
        return True
    if len(vis) != 2 or rules:
        return False
    head = vis[0]  # \vec / \hat / ... or a stretched accent (\overrightarrow{OA})
    return _is_accent_box(head) is not None or (isinstance(head, HCentered) and any(isinstance(c, Accent) for c in head.children))


def _node_text(node) -> str:
    chars: list[str] = []

    def collect(n):
        if isinstance(n, Char):
            chars.append(n.c)
        elif isinstance(n, (Hlist, Vlist)):
            for ch in n.children:
                collect(ch)

    collect(node)
    return "".join(chars)


OVERUNDER_NAMES = {"lim", "liminf", "limsup", "sup", "max", "min"}  # = mathtext Parser._overunder_functions


def _organic_segment(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rng: random.Random,
    bow_amp: float = 1.1,
    wob_amp: float = 0.45,
    n_pts: int = 9,
) -> list[tuple[float, float, float]]:
    """Hand-drawn segment with natural wrist arc, gentle 2-harmonic tremor, and Apple Pencil-matched pressure."""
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
        # Pressure envelope matched to real Apple Pencil median (~1.25-1.38 in stroke body, tapered tips)
        w = 0.92 + 0.44 * math.sin(math.pi * (0.12 + 0.76 * t)) + rng.uniform(-0.05, 0.05)
        pts.append((x0 + dx * t + nx * perp, y0 + dy * t + ny * perp, max(0.68, w)))
    return pts


def _piecewise_map(u: float, src_knots: list[float], dst_knots: list[float]) -> float:
    """Smooth monotone piecewise-linear mapping between normalized [0,1] knots and target coordinates."""
    if u <= src_knots[0]:
        return dst_knots[0]
    if u >= src_knots[-1]:
        return dst_knots[-1]
    for i in range(len(src_knots) - 1):
        a, b = src_knots[i], src_knots[i + 1]
        if u <= b:
            t = (u - a) / max(1e-6, b - a)
            return dst_knots[i] + t * (dst_knots[i + 1] - dst_knots[i])
    return dst_knots[-1]


def _stretch_real_delimiter(
    kind: str,
    x: float,
    y_top: float,
    y_bot: float,
    page_idx: int,
    rng: random.Random,
    bank,
) -> tuple[list[dict], tuple[float, float, float, float]] | None:
    """
    First-Principles Real-Glyph Stretching for Tall Delimiters ('(', ')', '[', ']', '{', '}', '|'):
    Uses the user's OWN Apple Pencil strokes from `personal_card.json` (with 5-step LRU + manifold
    crossover!) and applies zone-preserving anisotropic stretching so corners, lips, hooks, curls,
    cusps, and Apple Pencil pressure curves look 100% authentically handwritten at ANY height!
    """
    if bank is None:
        return None
    mirror = False
    lookup = kind
    if lookup not in bank.bank:
        if kind == "}" and "{" in bank.bank:
            lookup = "{"
            mirror = True
        elif kind == "]" and "[" in bank.bank:
            lookup = "["
            mirror = True
        else:
            return None

    chosen = bank.pick_size_matched(lookup, 24.0)
    if chosen is None or not chosen.get("strokes"):
        return None

    # Sample all strokes of the real delimiter glyph
    n_samp = 44 if kind in ("{", "}") else (36 if kind in ("[", "]") else 32)
    raw_strokes = []
    all_x, all_y = [], []
    for st in chosen["strokes"]:
        pts = sample_bezier_stroke_arclen(st, n_samples=n_samp)
        if pts:
            raw_strokes.append(pts)
            for px, py, _ in pts:
                all_x.append(px)
                all_y.append(py)
    if not raw_strokes:
        return None

    sx0, sx1 = min(all_x), max(all_x)
    sy0, sy1 = min(all_y), max(all_y)
    sw = max(1.0, sx1 - sx0)
    sh = max(4.0, sy1 - sy0)
    h = max(16.0, y_bot - y_top)
    ym = 0.5 * (y_top + y_bot)

    # Target horizontal width stays natural (never blows up 5x when stretching height!)
    if kind == "|":
        target_w = min(3.4, max(1.4, h * 0.042))
    elif kind in ("(", ")"):
        target_w = min(10.5, max(4.6, h * 0.145)) * rng.uniform(0.90, 1.10)
    elif kind in ("[", "]"):
        target_w = min(8.2, max(4.8, h * 0.115)) * rng.uniform(0.90, 1.10)
    else:  # '{', '}'
        target_w = min(11.5, max(6.8, h * 0.155)) * rng.uniform(0.90, 1.10)

    # Find real cusp y-fraction for '{' / '}' so 5-zone stretch preserves the cusp cleanly!
    u_cusp = 0.50
    if kind in ("{", "}"):
        mid_pts = [(px, (py - sy0) / sh) for st in raw_strokes for px, py, _ in st if 0.28 <= (py - sy0) / sh <= 0.72]
        if mid_pts:
            # '{' cusp pokes left (min x); '}' cusp pokes right (max x) before mirror
            best = min(mid_pts, key=lambda t: t[0]) if lookup == "{" else max(mid_pts, key=lambda t: t[0])
            u_cusp = min(0.65, max(0.35, best[1]))

    # Subtle organic wrist bow & tremor scaled gently by stretch factor (prevents "zoomed rubber" look)
    stretch_excess = max(0.0, h / max(12.0, sh) - 1.2)
    bow_amp = min(2.2, 0.35 * stretch_excess) * rng.uniform(-1.0, 1.0)
    wob_amp = min(0.55, 0.12 * stretch_excess)
    wob_freq = rng.uniform(1.8, 3.1)
    wob_phase = rng.uniform(0.0, 2.0 * math.pi)
    slant_extra = rng.uniform(-0.8, 0.8) * min(1.4, h / 55.0)
    p_scale = float(chosen.get("_p_scale", 1.0))
    w_s = 0.56 * p_scale

    out_strokes = []
    ox_all, oy_all = [], []
    for pts in raw_strokes:
        mapped = []
        for px, py, pw in pts:
            u = (py - sy0) / sh
            vx = (sx1 - px) / sw if mirror else (px - sx0) / sw

            # Zone-preserving vertical mapping
            if kind in ("[", "]") and h > sh * 1.15:
                cap_h = min(5.8, h * 0.13)
                ny = _piecewise_map(u, [0.0, 0.14, 0.86, 1.0], [y_top, y_top + cap_h, y_bot - cap_h, y_bot])
            elif kind in ("{", "}") and h > sh * 1.15:
                cap_h = min(7.2, h * 0.14)
                cusp_h = min(6.2, h * 0.12)
                c_lo = max(0.18, u_cusp - 0.10)
                c_hi = min(0.82, u_cusp + 0.10)
                ny = _piecewise_map(
                    u,
                    [0.0, 0.14, c_lo, c_hi, 0.86, 1.0],
                    [y_top, y_top + cap_h, ym - cusp_h, ym + cusp_h, y_bot - cap_h, y_bot],
                )
            else:
                ny = y_top + u * h

            # Horizontal position centered around x + organic wrist bow & micro-tremor
            t_v = (ny - y_top) / max(1.0, h)
            env = math.sin(math.pi * max(0.0, min(1.0, t_v)))
            trem = bow_amp * env + wob_amp * math.sin(wob_freq * math.pi * t_v + wob_phase) * env
            nx = x + (vx - 0.5) * target_w + slant_extra * (0.5 - t_v) + trem
            mapped.append((nx, ny, max(0.55, pw)))
            ox_all.append(nx)
            oy_all.append(ny)
        out_strokes.append({"page": page_idx, "pts": mapped, "width": w_s})

    return out_strokes, (min(ox_all), min(oy_all), max(ox_all), max(oy_all))


def _stretch_real_horizontal_brace(
    bx0: float,
    bx1: float,
    by: float,
    is_over: bool,
    page_idx: int,
    rng: random.Random,
    bank,
) -> tuple[list[dict], tuple[float, float, float, float], float, float] | None:
    """
    90°-Rotated 5-Zone Stretched Real User '{' for genuinely handwritten \\underbrace / \\overbrace!
    Preserves the user's real curls, central cusp, Apple Pencil pressure, and adds a sweeping hand-drawn arc.
    Returns `(strokes, bbox, cusp_x, cusp_y)`.
    """
    if bank is None or "{" not in bank.bank:
        return None
    chosen = bank.pick_size_matched("{", 24.0)
    if chosen is None or not chosen.get("strokes"):
        return None

    raw_strokes = []
    all_x, all_y = [], []
    for st in chosen["strokes"]:
        pts = sample_bezier_stroke_arclen(st, n_samples=52)
        if pts:
            raw_strokes.append(pts)
            for px, py, _ in pts:
                all_x.append(px)
                all_y.append(py)
    if not raw_strokes:
        return None

    sx0, sx1 = min(all_x), max(all_x)
    sy0, sy1 = min(all_y), max(all_y)
    sw = max(1.0, sx1 - sx0)
    sh = max(4.0, sy1 - sy0)
    span = max(24.0, bx1 - bx0)
    bm = 0.5 * (bx0 + bx1) + rng.uniform(-2.2, 2.2)

    # Locate the real cusp in '{' (minimum x in middle region)
    mid_pts = [(px, (py - sy0) / sh) for st in raw_strokes for px, py, _ in st if 0.28 <= (py - sy0) / sh <= 0.72]
    u_cusp = min(0.65, max(0.35, min(mid_pts, key=lambda t: t[0])[1])) if mid_pts else 0.50

    # Vertical depth of brace (organic hand-drawn height ~7..10.5pt)
    depth = min(10.5, max(7.2, span * 0.055)) * rng.uniform(0.90, 1.12)
    cap_w = min(9.5, span * 0.12)
    cusp_w = min(8.0, span * 0.10)
    c_lo = max(0.18, u_cusp - 0.09)
    c_hi = min(0.82, u_cusp + 0.09)

    # Sweeping natural wrist arc & gentle slope across the span (eliminates ruler-straight CAD lines!)
    slope_y = rng.uniform(-0.012, 0.012)
    arm_bow_l = rng.uniform(-1.3, 1.5)
    arm_bow_r = rng.uniform(-1.3, 1.5)
    wob_p = rng.uniform(0.0, 2.0 * math.pi)
    p_scale = float(chosen.get("_p_scale", 1.0))
    w_s = 0.55 * p_scale

    out_strokes = []
    ox_all, oy_all = [], []
    cusp_x, cusp_y = bm, by + (-depth if is_over else depth)
    best_cusp_dist = 1e9

    for pts in raw_strokes:
        mapped = []
        for px, py, pw in pts:
            u = (py - sy0) / sh
            # In '{', vx=0 is the cusp tip (leftmost), vx=1 is the open ends (rightmost)
            vx = (px - sx0) / sw
            nx = _piecewise_map(
                u,
                [0.0, 0.14, c_lo, c_hi, 0.86, 1.0],
                [bx0, bx0 + cap_w, bm - cusp_w, bm + cusp_w, bx1 - cap_w, bx1],
            )
            # For overbrace: open ends at y=by, cusp pokes UP (y = by - depth)
            # For underbrace: open ends at y=by, cusp pokes DOWN (y = by + depth)
            sgn = -1.0 if is_over else 1.0
            t_x = (nx - bx0) / span
            # Smooth sweeping arc on left arm & right arm
            if nx <= bm:
                t_arm = (nx - bx0) / max(1.0, bm - bx0)
                arm_arc = arm_bow_l * math.sin(math.pi * max(0.0, min(1.0, t_arm)))
            else:
                t_arm = (nx - bm) / max(1.0, bx1 - bm)
                arm_arc = arm_bow_r * math.sin(math.pi * max(0.0, min(1.0, t_arm)))
            wob = 0.42 * math.sin(3.2 * math.pi * t_x + wob_p) * math.sin(math.pi * max(0.0, min(1.0, t_x)))
            ny = by + sgn * (1.0 - vx) * depth + (nx - bm) * slope_y + arm_arc + wob
            mapped.append((nx, ny, max(0.55, pw)))
            ox_all.append(nx)
            oy_all.append(ny)
            if abs(u - u_cusp) < best_cusp_dist:
                best_cusp_dist = abs(u - u_cusp)
                cusp_x, cusp_y = nx, ny
        out_strokes.append({"page": page_idx, "pts": mapped, "width": w_s})

    return out_strokes, (min(ox_all), min(oy_all), max(ox_all), max(oy_all)), cusp_x, cusp_y


def _draw_tall_delimiter(
    kind: str,
    x: float,
    y_top: float,
    y_bot: float,
    page_idx: int,
    rng: random.Random,
    natural_slant: float = 0.05,
    bank=None,
) -> tuple[list[dict], tuple[float, float, float, float]]:
    """Synthesize a tall delimiter — preferring the user's REAL piecewise-stretched Apple Pencil glyph!"""
    if bank is not None and kind in ("(", ")", "[", "]", "{", "}", "|"):
        real = _stretch_real_delimiter(kind, x, y_top, y_bot, page_idx, rng, bank)
        if real is not None:
            return real
    if kind == "‖" and bank is not None:
        s1, b1 = _draw_tall_delimiter("|", x - 1.8, y_top, y_bot, page_idx, rng, natural_slant=natural_slant, bank=bank)
        s2, b2 = _draw_tall_delimiter("|", x + 1.8, y_top, y_bot, page_idx, rng, natural_slant=natural_slant, bank=bank)
        return s1 + s2, (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
    h = max(16.0, y_bot - y_top)
    ym = 0.5 * (y_top + y_bot)
    w_s = 0.58
    slant = natural_slant * min(h, 48.0) + rng.uniform(-1.0, 1.2) * min(1.3, h / 65.0)
    if kind == "|":
        pts = _organic_segment(
            x + slant * 0.5,
            y_top + rng.uniform(-0.8, 0.8),
            x - slant * 0.5,
            y_bot + rng.uniform(-0.8, 0.8),
            rng,
            bow_amp=min(2.0, h * 0.03),
            wob_amp=0.55,
            n_pts=max(8, int(h / 7)),
        )
        xs = [p[0] for p in pts]
        return [{"page": page_idx, "pts": pts, "width": w_s}], (min(xs), y_top, max(xs), y_bot)
    if kind in ("(", ")"):
        bulge = (-min(8.2, h * 0.16) if kind == "(" else min(8.2, h * 0.16)) * rng.uniform(0.88, 1.12)
        asym = rng.uniform(-0.05, 0.05)
        wob_p = rng.uniform(0.0, 2.0 * math.pi)
        pts = []
        n_p = max(13, int(h / 5))
        for i in range(n_p):
            t = i / (n_p - 1)
            st_val = max(0.0, math.sin(math.pi * max(0.0, min(1.0, t + asym * t * (1.0 - t)))))
            arc = st_val**0.55
            px = x + slant * (0.5 - t) + bulge * arc + 0.38 * math.sin(2.4 * math.pi * t + wob_p) * st_val
            py = y_top + h * t
            pts.append((px, py, 0.96 + 0.40 * st_val + rng.uniform(-0.05, 0.05)))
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
            "pts": _organic_segment(
                xt + lip_top, yt0 + rng.uniform(-1.1, 1.1), xt - 0.35 * (1 if kind == "[" else -1), yt0, rng, bow_amp=0.55, wob_amp=0.22, n_pts=5
            ),
            "width": w_s,
        }
        s_mid = {
            "page": page_idx,
            "pts": _organic_segment(
                xt, yt0 - rng.uniform(0.0, 0.8), xb, yb0 + rng.uniform(0.0, 0.8), rng, bow_amp=min(2.2, h * 0.032), wob_amp=0.65, n_pts=max(9, int(h / 7))
            ),
            "width": w_s,
        }
        s_bot = {
            "page": page_idx,
            "pts": _organic_segment(
                xb - 0.35 * (1 if kind == "[" else -1), yb0, xb + lip_bot, yb0 + rng.uniform(-1.1, 1.1), rng, bow_amp=0.55, wob_amp=0.22, n_pts=5
            ),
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
        s1 = {
            "page": page_idx,
            "pts": _organic_segment(x - sgn * w * 0.5, y_top, x + sgn * w * 0.5, ym_j, rng, bow_amp=0.6, wob_amp=0.25, n_pts=6),
            "width": w_s,
        }
        s2 = {
            "page": page_idx,
            "pts": _organic_segment(x + sgn * w * 0.5, ym_j, x - sgn * w * 0.5, y_bot, rng, bow_amp=0.6, wob_amp=0.25, n_pts=6),
            "width": w_s,
        }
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


def _sample_box_points(box: Box, dy: float = 0.0) -> list[tuple[float, float]]:
    """Sample ink points from a Box (fast cubic Bezier 4-pt sampling + polyline points) for silhouette kerning."""
    pts: list[tuple[float, float]] = []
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
                        px = u * u * u * cx + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3
                        py = u * u * u * cy + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3
                        pts.append((px, py + dy))
                    cx, cy = x3, y3
                elif op == "L":
                    cx, cy = ox + c[1], oy + c[2]
                    pts.append((cx, cy + dy))
        elif "pts" in st:
            for p in st["pts"]:
                pts.append((p[0], p[1] + dy))
    return pts


def optical_x_target(
    prev_box: Box,
    cur_box: Box,
    cur_sy: float,
    desired_gap: float,
    mode: str = "math",
    no_intrude: bool = False,
) -> float:
    """
    Silhouette-based optical kerning:
      - mode='math': 10-band with ±1.6pt pad & ±1 band dilation so superscripts never collide with host strokes.
      - mode='prose': 14-band tight contour kerning (no dilation) so English words NEVER split into fragments
        between ligatures and single glyphs!
    """
    is_prose = mode == "prose"
    if not is_prose and prev_box.sym in ("|", "‖", "]", ")", "}"):
        return prev_box.maxx + max(desired_gap, 1.55)

    pad_y = 0.45 if is_prose else 1.6
    y_lo = max(prev_box.miny, cur_box.miny + cur_sy) - pad_y
    y_hi = min(prev_box.maxy, cur_box.maxy + cur_sy) + pad_y
    if y_hi - y_lo < 1.2 or not prev_box.strokes or not cur_box.strokes:
        return prev_box.maxx + (desired_gap if is_prose else max(desired_gap, 1.35))

    n_bands = 14 if is_prose else 10
    p_pts = _sample_box_points(prev_box, 0.0)
    c_pts = _sample_box_points(cur_box, cur_sy)
    if not p_pts or not c_pts:
        return prev_box.maxx + (desired_gap if is_prose else max(desired_gap, 1.35))

    safe_gap = desired_gap if is_prose else max(desired_gap, 1.55)
    inv_h = n_bands / max(1.0, y_hi - y_lo)
    p_right = [-1e9] * n_bands
    c_left = [1e9] * n_bands
    for x, y in p_pts:
        if y_lo <= y <= y_hi:
            bi = min(n_bands - 1, max(0, int((y - y_lo) * inv_h)))
            bands = (bi,) if is_prose else (max(0, bi - 1), bi, min(n_bands - 1, bi + 1))
            for nb in bands:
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
    if is_prose:
        min_allowed = prev_box.maxx - min(1.6, cur_box.w * 0.16)
        return max(min_allowed, min(prev_box.maxx + safe_gap + 0.6, target_minx))
    # Superscripts never cross the host's right edge: a thin leading glyph (e.g. the minus in e^{-x})
    # would otherwise tuck over the host's shoulder and read as an accent on the host.
    min_allowed = prev_box.maxx + 0.7 if no_intrude else prev_box.maxx - min(2.4, cur_box.w * 0.22)
    return max(min_allowed, min(prev_box.maxx + safe_gap + 1.0, target_minx))


# amsmath/amssymb rewrites that matplotlib mathtext lacks; order matters.
_AMSMATH_REGEX_REWRITES: tuple[tuple[str, str], ...] = (
    # \mathcal{L} -> 'ℒ' BEFORE mathtext strips \mathcal, so plain L and calligraphic ℒ stay distinct.
    (r"\\mathcal\s*\{\s*L\s*\}", "ℒ"),
    (r"\\operatorname\*?\{([^}]*)\}", r"\\mathrm{\1}"),
    (r"\\pmod\s*\{([^}]*)\}", r"\\,(\\text{mod } \1)"),
    (r"\\pmod\s+([a-zA-Z0-9])", r"\\,(\\text{mod } \1)"),
)
_AMSMATH_TOKEN_REWRITES: tuple[tuple[str, str], ...] = (
    (r"\implies", r"\Rightarrow"),
    (r"\iff", r"\Leftrightarrow"),
    (r"\longrightarrow", r"\rightarrow"),
    (r"\Box", "□"),
    (r"\therefore", "∴"),
    (r"\because", "∵"),
    (r"\displaystyle", ""),
)
# Word-boundary-safe delimiter-size stripping so \bigotimes / \bigoplus are never mutilated.
_DELIMITER_SIZE_RE = re.compile(r"\\(?:Bigg|bigg|Big|big)[lr]?(?![a-zA-Z])")
_INLINE_SUBSTACK_RE = re.compile(r"\\substack\{([^}]*)\}")
_WORD_SPACING_PATTERN = r"(?:\\ |\\,|\\;|\\:|\\quad|\\qquad|~|\s)+"
_RESIDUAL_TEXT_RE = re.compile(r"\\text\{([^}]*)\}")
_RESIDUAL_NOT_RE = re.compile(r"\\not(?![a-zA-Z])(?:\{([^}]*)\}|\s*(\\[a-zA-Z]+|[a-zA-Z]))")
_RESIDUAL_LEFT_RIGHT_RE = re.compile(r"\\(left|right)(?![a-zA-Z])\.?")


def normalize_amsmath(latex: str) -> str:
    """Rewrite amsmath/amssymb commands that matplotlib mathtext lacks."""
    for pattern, repl in _AMSMATH_REGEX_REWRITES:
        latex = re.sub(pattern, repl, latex)
    for src, dst in _AMSMATH_TOKEN_REWRITES:
        latex = latex.replace(src, dst)
    return _DELIMITER_SIZE_RE.sub("", latex)


def inline_substack(latex: str) -> str:
    """Flatten any remaining inline \\substack{a\\\\b} into comma-separated text."""
    return _INLINE_SUBSTACK_RE.sub(lambda m: m.group(1).replace(r"\\", r",\,"), latex)


def _residual_not_repl(m: "re.Match[str]") -> str:
    inner = m.group(1) or m.group(2)
    return "\ue0f0" if inner == r"\partial" else inner


def normalize_residual_macros(latex: str) -> str:
    """Clean \\text, \\not, \\middle, \\vert and \\left/\\right left inside mathtext groups."""
    latex = _RESIDUAL_TEXT_RE.sub(lambda m: r"\mathrm{" + re.sub(r"\s+", r"\\,", m.group(1).strip()) + "}", latex)
    latex = _RESIDUAL_NOT_RE.sub(_residual_not_repl, latex)
    latex = latex.replace(r"\middle|", "|").replace(r"\middle\vert{}", "|").replace(r"\middle\vert", "|")
    latex = latex.replace(r"\vert{}", "|").replace(r"\vert", "|")
    return _RESIDUAL_LEFT_RIGHT_RE.sub("", latex)


def _is_plain_word_run(txt_cmd: str, txt_body: str, tail: str) -> bool:
    """\\text is always prose; \\operatorname/\\mathrm only when it is plain English not carrying _ or ^ scripts."""
    if txt_cmd == r"\text":
        return True
    after_s = tail.lstrip()
    has_script = bool(after_s) and after_s[0] in ("_", "^")
    return len(txt_body.strip()) >= 2 and not has_script and re.fullmatch(r"[A-Za-z0-9 .,\-]+", txt_body.strip()) is not None


def _glue_space_box(ch: Any, is_last: bool) -> Box | None:
    """Explicit whitespace glue/kern (`\\ `, `\\,`, `\\quad`, trailing operator kern) as a space box."""
    w = float(getattr(ch, "width", 0.0))
    if w >= 2.0:
        return Box([], 0, 0, 0, 0, is_space=True, space_w=min(18.0, max(3.6, w * 1.15)))
    if w >= 1.5 and is_last:
        return Box([], 0, 0, 0, 0, is_space=True, space_w=4.8)
    return None


def _hlist_child_shift(ch: Any) -> float:
    """Vertical shift of an hlist child; vlist blocks are already anchored to the math axis."""
    if isinstance(ch, Vlist):
        return 0.0
    sh = float(getattr(ch, "shift_amount", 0.0))
    if sh < -1.0:
        sh *= 1.18
    elif sh > 1.0:
        sh *= 1.12
    return sh


def _hlist_gap(b: Box, prev_sym: str, prev_block: bool, scripted: bool, gap_scale: float) -> float:
    gap = 2.3 * gap_scale
    if scripted:
        gap = 1.05 * gap_scale
    elif b.sym in WIDE_OPS or prev_sym in WIDE_OPS:
        gap = 5.0 * gap_scale * engine_knobs.current().op_gap_scale
    elif b.sym in MED_OPS or prev_sym in MED_OPS:
        gap = 3.3 * gap_scale * engine_knobs.current().op_gap_scale
    elif b.is_block or prev_block:
        gap = 3.8 * gap_scale
    elif prev_sym in (",", ":", ";"):
        gap = 4.2 * gap_scale
    return gap


def _assemble_hlist(out_boxes: list[Box], cur_x: float) -> Box | None:
    if not out_boxes:
        return None
    sts = [s for b in out_boxes for s in b.strokes]
    return Box(
        sts,
        min(b.minx for b in out_boxes),
        min(b.miny for b in out_boxes),
        max(cur_x, max(b.maxx for b in out_boxes)),
        max(b.maxy for b in out_boxes),
        sym=out_boxes[-1].sym if len(out_boxes) == 1 else "",
        is_block=any(b.is_block for b in out_boxes),
    )


class TeXBoxRenderer:
    def __init__(self, bank, rng: random.Random, page_idx: int = 0, base_fs: float = 13.5):
        self.bank = bank
        self.placer = bank.make_glyph_placer(page_idx=page_idx)
        self._gid = 0
        self.rng = rng
        self.page_idx = page_idx
        self.base_fs = base_fs
        # Separate math ligatures (used in math mode) vs English prose ligatures (used in \text{...})!
        _math_lig_set = {"sin", "cos", "tan", "sec", "lim", "exp", "log", "det", "ln", "dx", "dt", "dy", "du", "dv", "mod"}
        self.ligatures = sorted([k for k in bank.bank.keys() if k in _math_lig_set], key=len, reverse=True)
        self.english_ligatures = sorted([k for k in bank.bank.keys() if len(k) >= 2 and k.isalpha() and k.islower()], key=len, reverse=True)

    @contextmanager
    def _no_wild(self, on: bool = True) -> Iterator[None]:
        """While `on`, the bank draws no wild glyphs if knob wild_ctx="base" (scripts, fraction parts, accent bases)."""
        if not on:
            yield
            return
        self.bank.wild_block = getattr(self.bank, "wild_block", 0) + 1
        try:
            yield
        finally:
            self.bank.wild_block -= 1

    def _small(self, fs: float) -> bool:
        """Script font size (first-level scripts and mathtext fraction parts are 0.7 x the base size)."""
        return fs < self.base_fs * 0.85

    def _render_symbol(self, sym: str, fs: float) -> Box:
        # Keep prime `'` crisp and legible, and REMOVE the 0.82 double-shrink on scripts!
        # matplotlib already scales 1st-level scripts to 0.70*base_fs and 2nd-level to 0.50*base_fs;
        # enforce a natural human physiological floor (>= 0.58*base_fs) so subscripts NEVER blotch!
        if sym == "'":
            eff_fs = max(fs * 1.15, self.base_fs * 0.85)
        elif fs < self.base_fs * 0.85:
            eff_fs = max(fs, self.base_fs * 0.58)
        else:
            eff_fs = fs
        with self._no_wild(self._small(fs)):
            sts, bb = self.placer(sym, 0.0, 0.0, eff_fs, max(eff_fs * 0.48, 4.0), eff_fs * 0.7, 0.0, 0.0)
        if not sts:
            return Box([], 0.0, -eff_fs * 0.5, eff_fs * 0.4, 0.0, sym=sym)
        # Shift horizontally so minx == 0.0 (pure relative local coordinates!)
        dx = -bb[0]
        sts = self._tag([shift_stroke_xy(s, dx, 0.0) for s in sts], sym)
        return Box(sts, 0.0, bb[1], bb[2] - bb[0], bb[3], sym=sym)

    def _render_ligature(self, lig: str, fs: float) -> Box:
        eff_fs = max(fs, self.base_fs * 0.58) if fs < self.base_fs * 0.85 else fs
        with self._no_wild(self._small(fs)):
            chosen = self.bank.pick_size_matched(lig, eff_fs * 0.65, eff_fs)
            if chosen is None:
                return self._render_symbol(lig[0], fs)
            # Use bank's exact calibrated transform via placer!
            sts, bb = self.placer(lig, 0.0, 0.0, eff_fs, eff_fs * 0.52 * len(lig), eff_fs * 0.7, 0.0, 0.0)
        if not sts:
            return Box([], 0.0, -eff_fs * 0.5, eff_fs * 0.5 * len(lig), 0.0, sym=lig)
        dx = -bb[0]
        sts = self._tag([shift_stroke_xy(s, dx, 0.0) for s in sts], lig)
        return Box(sts, 0.0, bb[1], bb[2] - bb[0], bb[3], sym=lig, is_block=False)

    def _tag(self, sts: list[dict], sym: str) -> list[dict]:
        """Mark the strokes of one card glyph (`gid` unique per renderer, `sym` = card key) for layout analysis."""
        self._gid += 1
        return [{**st, "gid": self._gid, "sym": sym} for st in sts]

    @staticmethod
    def _role(sts: list[dict], r: str) -> list[dict]:
        """Prepend a structural role to each stroke's `lvl` path (outer -> inner): ^ sup, _ sub, n numerator,
        d denominator, r radicand, t text run. Layout-analysis metadata; rendering reads it only to size stroke_hooks
        on scripts."""
        return [{**st, "lvl": r + st.get("lvl", "")} for st in sts]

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
                (hx0, hy_j + self.rng.uniform(0.5, 1.6), 0.95),
                (hx0 + 0.24 * hook_w, hy_j - self.rng.uniform(0.4, 1.2), 1.22),
                (0.5 * (hx0 + 0.24 * hook_w + vx_j) + self.rng.uniform(-0.5, 0.5), 0.5 * (hy_j + vb_j), 1.32),
                (vx_j, vb_j, 1.38),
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
            "pts": [
                (px, py, pw * 1.24)
                for px, py, pw in synthesize_hand_rule(
                    rad_left - 0.4, top_j, rad_right + self.rng.uniform(-1.0, 1.6), top_j + self.rng.uniform(-0.8, 0.8), self.rng
                )
            ],
            "width": 0.56,
        }
        return Box(
            self._tag([st_down, st_up, st_bar], "√") + self._role(inner_s.strokes, "r"),
            0.0,
            rad_top - 1.5,
            rad_right,
            rad_bot,
            sym="√",
            is_block=True,
        )

    def _render_vlist(self, node: Vlist) -> Box | None:
        with self._no_wild(_wild_free_vlist(node)):
            meaningful = self._collect_vlist_items(node)
        if not meaningful:
            return None
        fraction = self._try_fraction_layout(meaningful)
        if fraction is not None:
            return fraction
        boxes = [(m[1], m[2]) for m in meaningful if m[0] == "box" and m[2].strokes]
        if not boxes:
            return None
        if len(boxes) == 1:
            return boxes[0][1]
        accent = self._try_accent_layout(boxes)
        if accent is not None:
            return accent
        script_pair = self._try_script_pair_layout(boxes)
        if script_pair is not None:
            return script_pair
        return self._stacked_operator_box(boxes)

    def _collect_vlist_items(self, node: Vlist) -> list[tuple]:
        """Rules and rendered visible children, dropping spacing kerns/glue and empty boxes."""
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
        return meaningful

    def _try_fraction_layout(self, meaningful: list[tuple]) -> Box | None:
        """[above..., Rule, below...] is a fraction; with only a below-part it is an overbar."""
        rule_indices = [i for i, m in enumerate(meaningful) if m[0] == "rule"]
        if len(rule_indices) != 1:
            return None
        ri = rule_indices[0]
        above = [m[2] for m in meaningful[:ri] if m[0] == "box" and m[2].strokes]
        below = [m[2] for m in meaningful[ri + 1 :] if m[0] == "box" and m[2].strokes]
        if above and below:
            return self._fraction_box(above[0], below[0])
        if below and not above:
            return self._overbar_box(below[0])
        return None

    def _frac_stack(self, num: Box, den: Box, bar_y: float) -> tuple[Box, Box, float]:
        """Numerator / denominator centred over a bar starting at x=0 -> (num, den, bar width).

        Default (TeX-like): bar = max(content, 12pt) + 2 x 3.5pt, clearances 4.0pt above / 4.6pt below. The F3 knobs
        fit the bar to the content like the user's ink (real bars span ~0.9-1.0x the wider part) with lognormal spread,
        never shorter than FRAC_MIN_COVER of the content so the stacking stays unambiguous."""
        kn = engine_knobs.current()
        content_w = max(num.w, den.w)
        frac_w = max(content_w, kn.frac_min_w) + 2.0 * kn.frac_pad
        if kn.frac_w_sd:
            frac_w *= math.exp(kn.frac_w_sd * max(-2.0, min(2.0, self.rng.gauss(0.0, 1.0))))
            frac_w = max(frac_w, FRAC_MIN_COVER * content_w)
        cx = 0.5 * frac_w
        num_s = num.shifted(cx - 0.5 * (num.minx + num.maxx), (bar_y - 4.0 * kn.frac_gap) - num.maxy)
        den_s = den.shifted(cx - 0.5 * (den.minx + den.maxx), (bar_y + 4.6 * kn.frac_gap) - den.miny)
        return num_s, den_s, frac_w

    def _fraction_box(self, num: Box, den: Box) -> Box:
        bar_y = -math_axis(self.base_fs)
        num_s, den_s, frac_w = self._frac_stack(num, den, bar_y)
        bar_st = {
            "page": self.page_idx,
            "pts": [(px, py, pw * 1.24) for px, py, pw in synthesize_hand_rule(0.0, bar_y, frac_w, bar_y, self.rng)],
            "width": 0.58,
        }
        sts = self._role(num_s.strokes, "n") + [bar_st] + self._role(den_s.strokes, "d")
        return Box(
            sts,
            min(0.0, num_s.minx, den_s.minx),
            min(num_s.miny, bar_y - 2.0),
            max(frac_w, num_s.maxx, den_s.maxx),
            max(den_s.maxy, bar_y + 2.0),
            sym="/",
            is_block=True,
        )

    def _overbar_box(self, b0: Box) -> Box:
        """Overbar only (e.g. \\overline{x})."""
        bar_y = b0.miny - 3.2
        bar_st = {
            "page": self.page_idx,
            "pts": synthesize_hand_rule(b0.minx - 1.0, bar_y, b0.maxx + 1.0, bar_y, self.rng),
            "width": 0.54,
        }
        return Box(b0.strokes + [bar_st], b0.minx - 1.0, bar_y - 1.0, b0.maxx + 1.0, b0.maxy, sym="¯", is_block=True)

    def _try_accent_layout(self, boxes: list[tuple]) -> Box | None:
        """Combining accent (\\vec{E}, \\hat{u}, \\dot{x}, ...) centred over a base."""
        acc_sym = _is_accent_box(boxes[0][0])
        if acc_sym is None or len(boxes) != 2:
            return None
        acc_b, base_b = boxes[0][1], boxes[1][1]
        # Compensate accent horizontal center for personal handwriting slant!
        slant_off = 0.42 * base_b.h * getattr(self.bank, "natural_slant", 0.05)
        cx = 0.5 * (base_b.minx + base_b.maxx) + slant_off
        acx = 0.5 * (acc_b.minx + acc_b.maxx)
        acc_s = acc_b.shifted(cx - acx, (base_b.miny - 2.8) - acc_b.maxy)
        return Box(
            base_b.strokes + acc_s.strokes,
            min(base_b.minx, acc_s.minx),
            min(base_b.miny, acc_s.miny),
            max(base_b.maxx, acc_s.maxx),
            max(base_b.maxy, acc_s.maxy),
            sym=base_b.sym,
            is_block=True,
        )

    def _try_script_pair_layout(self, boxes: list[tuple]) -> Box | None:
        """Compact sup+sub pair (n_i^2, \\int_0^\\pi); kept raw so _render_hlist can re-anchor it to an integral."""
        if not (
            len(boxes) == 2 and boxes[0][1].h < self.base_fs * 0.95 and boxes[1][1].h < self.base_fs * 0.95 and not isinstance(boxes[0][0], HCentered)
        ):  # mathtext wraps only over/under limits in HCentered
            return None
        up_b, lo_b = boxes[0][1], boxes[1][1]
        sf = self._script_sf(self.base_fs)
        if sf != 1.0:
            up_b, lo_b = up_b.scaled(sf, up_b.minx, up_b.maxy), lo_b.scaled(sf, lo_b.minx, lo_b.miny)
        up_s = up_b.shifted(-up_b.minx, (-self.base_fs * 0.48) - up_b.maxy)
        lo_s = lo_b.shifted(-lo_b.minx, (-self.base_fs * 0.14) - lo_b.miny)
        sts = self._role(up_s.strokes, "^") + self._role(lo_s.strokes, "_")
        res_box = Box(
            sts,
            min(up_s.minx, lo_s.minx),
            min(up_s.miny, lo_s.miny),
            max(up_s.maxx, lo_s.maxx),
            max(up_s.maxy, lo_s.maxy),
            sym="",
            is_block=False,
            is_script=True,
        )
        res_box._script_pair = (up_b, lo_b)
        return res_box

    def _script_sf(self, host_fs: float) -> float:
        """Knob script_scale for scripts of a base-level host; scripts of scripts are left as mathtext sized them."""
        return engine_knobs.current().script_scale if host_fs >= SCRIPT_HOST_FS * self.base_fs else 1.0

    def _stacked_operator_box(self, boxes: list[tuple]) -> Box:
        """Stacked operator (\\sum_{i=1}^n, \\lim_{n->inf}, \\prod): limits stacked around the anchor."""
        anchor_idx = self._stacked_anchor_index(boxes)
        max_w = max(b.w for _, b in boxes)
        cx = 0.5 * max_w
        placed_b: list[Box | None] = [None] * len(boxes)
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
        # anchor first, then limits tagged over/under (analysis order only; same strokes)
        sts = placed_b[anchor_idx].strokes + [
            s for i, b in enumerate(placed_b) if i != anchor_idx and b is not None for s in self._role(b.strokes, "o" if i < anchor_idx else "u")
        ]
        return Box(
            sts,
            min(b.minx for b in all_b),
            min(b.miny for b in all_b),
            max(b.maxx for b in all_b),
            max(b.maxy for b in all_b),
            sym=anchor.sym,
            is_block=True,
        )

    @staticmethod
    def _stacked_anchor_index(boxes: list[tuple]) -> int:
        """The operator name (\\lim, \\max) anchors if present; otherwise the main operator box."""
        named = [i for i, (n, _) in enumerate(boxes) if _node_text(n) in OVERUNDER_NAMES]
        if named:
            return named[0]
        anchor_idx = 1 if len(boxes) >= 3 else 0
        # If 2 items and the second one is taller (e.g. upper limit + sum), anchor on second
        if len(boxes) == 2 and boxes[1][1].h > boxes[0][1].h * 1.15:
            anchor_idx = 1
        return anchor_idx

    def _render_hlist(self, node: Hlist) -> Box | None:
        ch_list = node.children
        rendered = self._collect_hlist_items(ch_list)
        if not rendered:
            return None
        return self._place_hlist_items(rendered, ch_list)

    def _collect_hlist_items(self, ch_list: list[Any]) -> list[tuple[Box, float]]:
        """Render each child to (box, shift_y); a radical or ligature consumes several children."""
        n = len(ch_list)
        rendered: list[tuple[Box, float]] = []
        i = 0
        while i < n:
            ch = ch_list[i]
            radical = self._try_radical_at(ch_list, i)
            if radical is not None:
                rendered.append((radical, 0.0))
                i += 2
                continue
            lig = self._match_ligature_at(ch_list, i)
            if lig is not None:
                rendered.append((self._render_ligature(lig, ch.fontsize), 0.0))
                i += len(lig)
                continue
            if isinstance(ch, (Kern, Glue)):
                space = _glue_space_box(ch, is_last=(i == n - 1))
                if space is not None:
                    rendered.append((space, 0.0))
                i += 1
                continue
            b = self.render_node(ch)
            if b is not None and (b.strokes or b.is_space):
                rendered.append((b, _hlist_child_shift(ch)))
            i += 1
        return rendered

    def _try_radical_at(self, ch_list: list[Any], i: int) -> Box | None:
        """Square root = [AutoHeightChar('√'), Vlist([Rule, radicand])]."""
        if not (_is_sqrt_node(ch_list[i]) and i + 1 < len(ch_list) and isinstance(ch_list[i + 1], Vlist)):
            return None
        rad_children = [c for c in ch_list[i + 1].children if not isinstance(c, (Rule, Kern, Glue))]
        if not rad_children:
            return None
        return self._render_radical(rad_children[-1])

    def _match_ligature_at(self, ch_list: list[Any], i: int) -> str | None:
        """Personal ligature (dx, sin, ...) whose Char run starts at index i."""
        ch = ch_list[i]
        if not (isinstance(ch, Char) and ch.c.isalpha()):
            return None
        n = len(ch_list)
        for lig in self.ligatures:
            L = len(lig)
            if i + L <= n and all(isinstance(ch_list[i + k], Char) and ch_list[i + k].c == lig[k] for k in range(L)):
                return lig
        return None

    def _place_hlist_items(self, rendered: list[tuple[Box, float]], ch_list: list[Any]) -> Box | None:
        """Place children left-to-right with fs-proportional breathing room & host-aware script anchoring."""
        # Scale spacing gently with the local Hlist font size so subscript expressions (i=1, k-1) stay crisp!
        local_fs = next((float(getattr(c, "fontsize", self.base_fs)) for c in ch_list if isinstance(c, Char)), self.base_fs)
        gap_scale = min(1.05, max(0.66, local_fs / max(6.0, self.base_fs)))
        script_sf = self._script_sf(local_fs)
        out_boxes: list[Box] = []
        cur_x = 0.0
        prev_sym = ""
        prev_block = False
        space_before = False
        for b, sy in rendered:
            if b.is_space:
                cur_x += b.space_w * gap_scale
                prev_sym = " "
                prev_block = False
                space_before = space_before or b.space_w >= 0.5 * self.base_fs  # \quad-like, not operator spacing
                continue

            is_sup = (not b.is_script) and (sy < -1.2)
            is_sub = (not b.is_script) and (sy > 1.0)
            if (is_sup or is_sub) and script_sf != 1.0:
                b = b.scaled(script_sf, b.minx, b.miny if is_sub else b.maxy)
            if b.is_script and out_boxes and out_boxes[-1].sym in ("∫", "∬", "∮") and hasattr(b, "_script_pair"):
                bs = self._integral_limit_pair_box(out_boxes[-1], b._script_pair)
                out_boxes.append(bs)
                cur_x = max(cur_x, bs.maxx)
                prev_sym = ""
                prev_block = False
                continue
            eff_sy = self._script_offset_y(out_boxes, b, sy, is_sup, is_sub)
            if out_boxes:
                scripted = b.is_script or is_sup or is_sub
                gap = _hlist_gap(b, prev_sym, prev_block, scripted, gap_scale)
                jit = engine_knobs.current().gap_jitter
                if scripted and not prev_block and prev_sym != " ":
                    opt_x = optical_x_target(out_boxes[-1], b, eff_sy, gap, no_intrude=is_sup)
                    cur_x = opt_x + self.rng.uniform(-0.15 * jit, 0.20 * jit)
                else:
                    cur_x += gap + self.rng.uniform(-0.18 * jit, 0.25 * jit)
            bs = b.shifted(cur_x - b.minx, eff_sy)
            if is_sup or is_sub:
                bs.strokes = self._role(bs.strokes, "^" if is_sup else "_")
            if space_before and bs.strokes:  # analysis-only: a \quad-sized math space precedes this glyph (not \, or operator spacing)
                bs.strokes = [{**bs.strokes[0], "spb": 1}] + bs.strokes[1:]
            space_before = False
            out_boxes.append(bs)
            cur_x = max(cur_x, bs.maxx)
            prev_sym = b.sym
            prev_block = b.is_block
        return _assemble_hlist(out_boxes, cur_x)

    def _integral_limit_pair_box(self, host: Box, pair: tuple[Box, Box]) -> Box:
        """Spread an integral's limits beside its top and bottom hooks."""
        up_raw, lo_raw = pair
        up_target_y = host.miny + 0.14 * host.h
        lo_target_y = host.maxy - 0.06 * host.h
        up_s = up_raw.shifted(host.maxx + 1.2 - up_raw.minx, up_target_y - up_raw.miny)
        # Tuck lower limit slightly left under the slanted bottom of the integral sign!
        lo_s = lo_raw.shifted(host.maxx - 2.2 - lo_raw.minx, lo_target_y - lo_raw.maxy)
        return Box(
            self._role(up_s.strokes, "^") + self._role(lo_s.strokes, "_"),
            min(up_s.minx, lo_s.minx),
            min(up_s.miny, lo_s.miny),
            max(up_s.maxx, lo_s.maxx),
            max(up_s.maxy, lo_s.maxy),
            sym="",
            is_block=False,
            is_script=True,
        )

    def _script_offset_y(self, out_boxes: list[Box], b: Box, sy: float, is_sup: bool, is_sub: bool) -> float:
        """Vertical shift for a script: superscripts sit above the host, subscripts below it."""
        if is_sup:
            if out_boxes:
                host = out_boxes[-1]
                if host.sym in ("∫", "∬", "∮"):
                    target_bot = host.miny + 0.28 * host.h
                else:
                    target_bot = min(-0.42 * self.base_fs, host.miny + 0.38 * host.h)
            else:
                target_bot = -0.45 * self.base_fs
            return target_bot - b.maxy
        if is_sub:
            if out_boxes and out_boxes[-1].sym in ("∫", "∬", "∮"):
                host = out_boxes[-1]
                return (host.maxy - 0.06 * host.h) - b.maxy
            target_top = -0.14 * self.base_fs
            return target_top - b.miny
        return sy

    def render_node(self, node) -> Box | None:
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
        grid: list[list[Box | None]] = []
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
        placed: list[Box] = []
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
            dy_center = (-math_axis(fs)) - 0.5 * (g_miny + g_maxy)
            placed = [b.shifted(0.0, dy_center) for b in placed]
            g_miny += dy_center
            g_maxy += dy_center

        ld, rd = {
            "pmatrix": ("(", ")"),
            "bmatrix": ("[", "]"),
            "vmatrix": ("|", "|"),
            "matrix": ("", ""),
            "cases": ("{", ""),
            "aligned": ("", ""),
        }[env_kind]
        sts = [s for b in placed for s in b.strokes]
        minx, maxx = g_minx, g_maxx
        if ld:
            ls, lbb = _draw_tall_delimiter(
                ld, g_minx - 5.5, g_miny - 3.0, g_maxy + 3.0, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
            )
            ls = self._tag(ls, "tall" + ld)
            sts.extend(ls)
            minx = min(minx, lbb[0])
        if rd:
            rs, rbb = _draw_tall_delimiter(
                rd, g_maxx + 5.5, g_miny - 3.0, g_maxy + 3.0, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
            )
            rs = self._tag(rs, "tall" + rd)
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
    def _extract_balanced_brace(s: str, start: int) -> tuple[str, int]:
        assert s[start] == "{"
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
                depth += 1
            elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return s[start + 1 : i], i + 1
        return s[start + 1 :], len(s)

    @staticmethod
    def _find_matching_env(s: str, start: int) -> tuple[str, str, int] | None:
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
                    return env_name, s[body_start : tm.start()], tm.end()
            pos = tm.end()
        return None

    @staticmethod
    def _split_top_level(body: str, sep: str) -> list[str]:
        """Split `body` by `sep` ('\\\\' or '&') ONLY at env-nesting depth 0 and brace depth 0!"""
        out: list[str] = []
        buf: list[str] = []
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
    def _parse_delim_token(s: str, pos: int) -> tuple[str, int]:
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if pos >= len(s):
            return "", pos
        for tok, norm in (
            (r"\langle", "<"),
            (r"\rangle", ">"),
            (r"\Vert", "‖"),
            (r"\|", "‖"),
            (r"\vert{}", "|"),
            (r"\vert", "|"),
            (r"\{", "{"),
            (r"\}", "}"),
            ("(", "("),
            (")", ")"),
            ("[", "["),
            ("]", "]"),
            ("|", "|"),
            (".", ""),
        ):
            if s.startswith(tok, pos):
                return norm, pos + len(tok)
        return s[pos], pos + 1

    @classmethod
    def _find_matching_left_right(cls, s: str, start: int) -> tuple[str, str, str, int] | None:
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
                    return ld, s[body_start : tm.start()], rd, after_rd
                pos = tm.end()
        return None

    def _concat_boxes(self, parts: list[Box], gap: float = 3.5, gaps: list[float] | None = None) -> Box | None:
        """Concatenate boxes horizontally; `gaps[i-1]` (if given) overrides `gap` before parts[i]."""
        if not parts:
            return None
        out: list[Box] = []
        cur_x = 0.0
        for i, p in enumerate(parts):
            if out:
                prev_s = out[-1].sym
                cur_s = p.sym
                eff_gap = gaps[i - 1] if gaps is not None else gap
                if prev_s in WIDE_OPS or cur_s in WIDE_OPS:
                    eff_gap = max(eff_gap, 5.0 * engine_knobs.current().op_gap_scale)
                elif prev_s in MED_OPS or cur_s in MED_OPS:
                    eff_gap = max(eff_gap, 3.6 * engine_knobs.current().op_gap_scale)
                elif prev_s in ("∫", "∬", "∮", "∑", "∏"):
                    eff_gap = max(eff_gap, 4.2)
                cur_x += eff_gap
            ps = p.shifted(cur_x - p.minx, 0.0)
            out.append(ps)
            cur_x = ps.maxx
        sts = [s for b in out for s in b.strokes]
        return Box(
            sts,
            min(b.minx for b in out),
            min(b.miny for b in out),
            max(b.maxx for b in out),
            max(b.maxy for b in out),
            sym=out[-1].sym,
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
        inner_sts: list[dict[str, Any]] = []
        minx, maxx = 1e9, -1e9
        for si, sb in enumerate(seg_boxes):
            if si > 0:
                cur_x += 4.5
                ms, mbb = _draw_tall_delimiter(
                    "|", cur_x, g_miny - 2.0, g_maxy + 2.0, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
                )
                ms = self._tag(ms, "tall" + "|")
                inner_sts.extend(ms)
                minx = min(minx, mbb[0])
                maxx = max(maxx, mbb[2])
                cur_x = mbb[2] + 4.5
            sbs = sb.shifted(cur_x - sb.minx, 0.0)
            inner_sts.extend(sbs.strokes)
            minx = min(minx, sbs.minx)
            maxx = max(maxx, sbs.maxx)
            cur_x = sbs.maxx

        y_top, y_bot = g_miny - 2.5, g_maxy + 2.5
        inner_has_tall = any(sb.is_block for sb in seg_boxes)
        delim_pad = 5.8 if (tall and inner_has_tall) else 4.2
        out_sts = list(inner_sts)
        if ld:
            if tall:
                ls, lbb = _draw_tall_delimiter(
                    ld, minx - delim_pad, y_top, y_bot, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
                )
                ls = self._tag(ls, "tall" + ld)
                out_sts.extend(ls)
                minx = min(minx, lbb[0])
                g_miny = min(g_miny, lbb[1])
                g_maxy = max(g_maxy, lbb[3])
            else:
                lb = self._render_symbol(ld, fs)
                lbs = lb.shifted(minx - lb.w - 1.5 - lb.minx, 0.0)
                out_sts.extend(lbs.strokes)
                minx = min(minx, lbs.minx)
                g_miny = min(g_miny, lbs.miny)
                g_maxy = max(g_maxy, lbs.maxy)
        if rd:
            if tall:
                rs, rbb = _draw_tall_delimiter(
                    rd, maxx + delim_pad, y_top, y_bot, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
                )
                rs = self._tag(rs, "tall" + rd)
                out_sts.extend(rs)
                maxx = max(maxx, rbb[2])
                g_miny = min(g_miny, rbb[1])
                g_maxy = max(g_maxy, rbb[3])
            else:
                rb = self._render_symbol(rd, fs)
                rbs = rb.shifted(maxx + 1.5 - rb.minx, 0.0)
                out_sts.extend(rbs.strokes)
                maxx = max(maxx, rbs.maxx)
                g_miny = min(g_miny, rbs.miny)
                g_maxy = max(g_maxy, rbs.maxy)
        return Box(out_sts, minx, g_miny, maxx, g_maxy, is_block=tall)

    def _render_overbrace(self, expr_tex: str, sup_tex: str, fs: float) -> Box:
        eb = self.render_latex_fragment(expr_tex, fs)
        if eb is None or not eb.strokes:
            return Box([], 0, -fs, fs, 0, is_block=True)
        sb = self.render_latex_fragment(sup_tex, fs * 0.78) if sup_tex else None
        bx0, bx1 = eb.minx, eb.maxx
        bm = 0.5 * (bx0 + bx1)
        by = eb.miny - 3.5
        real_b = _stretch_real_horizontal_brace(bx0, bx1, by, True, self.page_idx, self.rng, self.bank)
        if real_b is not None:
            b_sts, b_bb, cusp_x, cusp_y = real_b
            sts = list(eb.strokes) + b_sts
            minx, miny, maxx, maxy = min(eb.minx, b_bb[0]), min(eb.miny, b_bb[1]), max(eb.maxx, b_bb[2]), eb.maxy
        else:
            cusp_x, cusp_y = bm, by - 6.0
            sts = list(eb.strokes) + [{"page": self.page_idx, "pts": _organic_segment(bx0, by, bx1, by, self.rng), "width": 0.55}]
            minx, miny, maxx, maxy = eb.minx, cusp_y - 1.0, eb.maxx, eb.maxy
        if sb and sb.strokes:
            sb_s = sb.shifted(cusp_x - 0.5 * (sb.minx + sb.maxx), (miny - 3.2) - sb.maxy)
            sts.extend(self._role(sb_s.strokes, "o"))
            minx = min(minx, sb_s.minx)
            maxx = max(maxx, sb_s.maxx)
            miny = min(miny, sb_s.miny)
        return Box(sts, minx, miny, maxx, maxy, is_block=True)

    def _render_cfrac(self, num_tex: str, den_tex: str, fs: float) -> Box:
        """Render \\cfrac at display size (never shrinking 5-level continued fractions to dust!)."""
        sub_fs = max(fs * 0.90, 9.5)
        with self._no_wild():
            num = self.render_latex_fragment(num_tex, sub_fs)
            den = self.render_latex_fragment(den_tex, sub_fs)
        if not num or not den:
            return num or den or Box([], 0, -fs, fs, 0)
        bar_y = -math_axis(fs)
        num_s, den_s, frac_w = self._frac_stack(num, den, bar_y)
        bar_st = {"page": self.page_idx, "pts": synthesize_hand_rule(0.0, bar_y, frac_w, bar_y, self.rng), "width": 0.58}
        return Box(
            self._role(num_s.strokes, "n") + [bar_st] + self._role(den_s.strokes, "d"),
            min(0.0, num_s.minx, den_s.minx),
            min(num_s.miny, bar_y - 2.0),
            max(frac_w, num_s.maxx, den_s.maxx),
            max(den_s.maxy, bar_y + 2.0),
            sym="/",
            is_block=True,
        )

    def _render_binom(self, top_tex: str, bot_tex: str, fs: float) -> Box:
        sub_fs = fs * 0.86
        with self._no_wild():
            tb = self.render_latex_fragment(top_tex, sub_fs)
            bb = self.render_latex_fragment(bot_tex, sub_fs)
        if not tb or not bb:
            return tb or bb or Box([], 0, -fs, fs, 0)
        w = max(tb.w, bb.w, 8.0)
        cx = 0.5 * w
        ym = -math_axis(fs)
        ts = tb.shifted(cx - 0.5 * (tb.minx + tb.maxx), (ym - 2.5) - tb.maxy)
        bs = bb.shifted(cx - 0.5 * (bb.minx + bb.maxx), (ym + 2.5) - bb.miny)
        y_top, y_bot = ts.miny - 2.0, bs.maxy + 2.0
        ls, lbb = _draw_tall_delimiter(
            "(", min(ts.minx, bs.minx) - 4.2, y_top, y_bot, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
        )
        ls = self._tag(ls, "tall" + "(")
        rs, rbb = _draw_tall_delimiter(
            ")", max(ts.maxx, bs.maxx) + 4.2, y_top, y_bot, self.page_idx, self.rng, natural_slant=getattr(self.bank, "natural_slant", 0.05), bank=self.bank
        )
        rs = self._tag(rs, "tall" + ")")
        return Box(self._role(ts.strokes, "n") + self._role(bs.strokes, "d") + ls + rs, lbb[0], y_top, rbb[2], y_bot, is_block=True)

    def _render_xrightarrow(self, label_tex: str, fs: float) -> Box:
        lb = self.render_latex_fragment(label_tex, fs * 0.72) if label_tex.strip() else None
        aw = max(18.0, (lb.w + 10.0) if lb else 18.0)
        ay = -math_axis(fs)
        shaft = synthesize_hand_rule(0.0, ay, aw, ay, self.rng)
        head = [(aw - 3.6, ay - 2.5, 0.88), (aw, ay, 1.05), (aw - 3.6, ay + 2.5, 0.88)]
        sts = self._tag([{"page": self.page_idx, "pts": shaft, "width": 0.54}, {"page": self.page_idx, "pts": head, "width": 0.54}], "→")
        minx, miny, maxx, maxy = 0.0, ay - 3.0, aw, ay + 3.0
        if lb and lb.strokes:
            ls = lb.shifted(0.5 * aw - 0.5 * (lb.minx + lb.maxx), (ay - 3.6) - lb.maxy)
            sts.extend(self._role(ls.strokes, "o"))
            minx = min(minx, ls.minx)
            miny = min(miny, ls.miny)
            maxx = max(maxx, ls.maxx)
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
        placed: list[Box] = [op_b.shifted(cx - 0.5 * (op_b.minx + op_b.maxx), 0.0)]
        if sup_b and sup_b.strokes:
            placed.append(sup_b.shifted(cx - 0.5 * (sup_b.minx + sup_b.maxx), (placed[0].miny - 2.6) - sup_b.maxy))
        cur_y = placed[0].maxy + 2.8
        for rb in row_boxes:
            rbs = rb.shifted(cx - 0.5 * (rb.minx + rb.maxx), cur_y - rb.miny)
            placed.append(rbs)
            cur_y = rbs.maxy + 2.2
        has_sup = bool(sup_b and sup_b.strokes)
        sts = placed[0].strokes + [st for k, b in enumerate(placed[1:], 1) for st in self._role(b.strokes, "o" if (has_sup and k == 1) else "u")]
        return Box(
            sts,
            min(b.minx for b in placed),
            min(b.miny for b in placed),
            max(b.maxx for b in placed),
            max(b.maxy for b in placed),
            sym=op_sym,
            is_block=True,
        )

    def _render_text_box(self, text: str, fs: float) -> Box:
        """
        Dedicated English/prose TextBox renderer for \\text{...}, \\operatorname{...}, and multi-letter \\mathrm{...}:
        Uses tight `mode='prose'` optical kerning, all 30 real English ligatures, smooth AR(1) baseline flow,
        so math-mode words (MultiHead, Concat, Attention, s.t., model)
        match the exact handwriting rhythm of surrounding English prose!
        """
        if not text:
            return Box([], 0, -fs * 0.6, 0, 0)
        prev_run = getattr(self.bank, "text_run", False)
        self.bank.text_run = True
        try:
            return self._text_run_box(text, fs)
        finally:
            self.bank.text_run = prev_run

    def _text_run_box(self, text: str, fs: float) -> Box:
        lead_sp = text.startswith(" ")
        trail_sp = text.endswith(" ")
        words = text.strip().split()
        kn = engine_knobs.current()
        word_gap = max(5.2, fs * 0.52) * kn.word_gap_scale
        cur_x = word_gap * 0.6 if lead_sp else 0.0
        out_boxes: list[Box] = []

        for wi, word in enumerate(words):
            if wi > 0:
                cur_x += word_gap + self.rng.uniform(-0.3, 0.4)
            word_dy = self.rng.uniform(-0.14, 0.14)
            prev_ch = ""
            i = 0
            while i < len(word):
                matched_lig = None
                for lig in self.english_ligatures:
                    if word.startswith(lig, i):
                        matched_lig = lig
                        break
                if matched_lig is not None and kn.text_lig < 1.0 and self.rng.random() >= kn.text_lig:
                    matched_lig = None  # knob text_lig: write this letter group as separate card letters
                if matched_lig is not None:
                    cb = self._render_ligature(matched_lig, fs)
                    first_ch, last_ch = matched_lig[0], matched_lig[-1]
                    step = len(matched_lig)
                else:
                    ch = word[i]
                    first_ch = last_ch = ch
                    step = 1
                    cb = self._render_symbol(ch, fs)
                word_dy = max(-0.30, min(0.30, 0.68 * word_dy + self.rng.uniform(-0.11, 0.11)))
                if out_boxes and i > 0:
                    if first_ch in "-–—" or prev_ch in "-–—":
                        cur_x = out_boxes[-1].maxx + 1.55 + self.rng.uniform(-0.10, 0.14)
                    else:
                        base_gap = 0.68 if first_ch in ".,;:!?)']\"" else 0.90
                        if kn.prose_gap_mode == "contour":
                            g = max(0.0, self._prose_min_gap(kn, fs))
                            cur_x = optical_x_target(out_boxes[-1], cb, word_dy, base_gap + g, mode="prose") + self.rng.uniform(-0.08, 0.10)
                        else:
                            cur_x = optical_x_target(out_boxes[-1], cb, word_dy, base_gap, mode="prose") + self.rng.uniform(-0.08, 0.10)
                            cur_x = max(cur_x, out_boxes[-1].maxx + self._prose_min_gap(kn, fs))
                bs = cb.shifted(cur_x - cb.minx, word_dy)
                out_boxes.append(bs)
                cur_x = max(cur_x, bs.maxx)
                prev_ch = last_ch
                i += step

        if not out_boxes:
            return Box([], 0, -fs * 0.5, cur_x, 0)
        if trail_sp:
            cur_x += word_gap * 0.75
        sts = self._role([s for b in out_boxes for s in b.strokes], "t")
        return Box(
            sts,
            min(b.minx for b in out_boxes),
            min(b.miny for b in out_boxes),
            max(cur_x, max(b.maxx for b in out_boxes)),
            max(b.maxy for b in out_boxes),
        )

    def _prose_min_gap(self, kn: engine_knobs.Knobs, fs: float) -> float:
        """Sampled minimum clear ink gap between consecutive \\text glyphs (-inf = kerning only; draws no rng then)."""
        if kn.prose_gap_xh <= 0 or (kn.prose_gap_p < 1.0 and self.rng.random() >= kn.prose_gap_p):
            return -math.inf
        xh = fs * kn.xh_frac
        g = kn.prose_gap_xh * xh
        if kn.prose_gap_sigma > 0:
            g *= math.exp(self.rng.gauss(0.0, kn.prose_gap_sigma))
        return min(g, kn.prose_gap_cap_xh * xh) if kn.prose_gap_cap_xh > 0 else g

    def _render_underbrace(self, expr_tex: str, sub_tex: str, fs: float) -> Box:
        eb = self.render_latex_fragment(expr_tex, fs)
        if eb is None or not eb.strokes:
            return Box([], 0, -fs, fs, 0, is_block=True)
        sb = self.render_latex_fragment(sub_tex, fs * 0.78) if sub_tex else None
        bx0, bx1 = eb.minx, eb.maxx
        bm = 0.5 * (bx0 + bx1)
        by = eb.maxy + 3.2
        real_b = _stretch_real_horizontal_brace(bx0, bx1, by, False, self.page_idx, self.rng, self.bank)
        if real_b is not None:
            b_sts, b_bb, cusp_x, cusp_y = real_b
            sts = list(eb.strokes) + b_sts
            minx, miny, maxx, maxy = min(eb.minx, b_bb[0]), eb.miny, max(eb.maxx, b_bb[2]), max(eb.maxy, b_bb[3])
        else:
            cusp_x = bm
            sts = list(eb.strokes) + [{"page": self.page_idx, "pts": _organic_segment(bx0, by, bx1, by, self.rng), "width": 0.55}]
            minx, miny, maxx, maxy = eb.minx, eb.miny, eb.maxx, by + 6.5
        if sb and sb.strokes:
            sb_s = sb.shifted(cusp_x - 0.5 * (sb.minx + sb.maxx), (maxy + 2.8) - sb.miny)
            sts.extend(self._role(sb_s.strokes, "u"))
            minx = min(minx, sb_s.minx)
            maxx = max(maxx, sb_s.maxx)
            maxy = max(maxy, sb_s.maxy)
        return Box(sts, minx, miny, maxx, maxy, is_block=True)

    def render_latex_fragment(self, latex: str, fs: float) -> Box | None:
        latex = latex.strip().strip("$")
        if not latex:
            return None
        latex = normalize_amsmath(latex)
        # Structural splits run in priority order; each claims the first top-level construct it finds.
        box = self._render_bigop_substack_split(latex, fs)
        if box is not None:
            return box
        latex = inline_substack(latex)
        for split in (
            self._render_env_split,
            self._render_brace_split,
            self._render_left_right_split,
            self._render_cfrac_split,
            self._render_binom_split,
            self._render_xrightarrow_split,
            self._render_not_split,
            self._render_text_run_split,
            self._render_frac_with_macros_split,
        ):
            box = split(latex, fs)
            if box is not None:
                return box
        root = _mt_parser.parse(f"${normalize_residual_macros(latex)}$", _mt_fonts, fs, dpi=72)
        return self.render_node(root)

    # --- helpers for structural splits -------------------------------------------------------

    def _render_optional_fragment(self, latex: str, fs: float) -> Box | None:
        """Render a fragment, or None when it is blank."""
        if not latex.strip():
            return None
        return self.render_latex_fragment(latex, fs)

    def _concat_parts(self, parts: list[Box | None], gap: float) -> Box | None:
        return self._concat_boxes([p for p in parts if p is not None], gap=gap)

    def _two_brace_args(self, s: str, start: int) -> tuple[str, str, int] | None:
        """Read two consecutive `{...}` groups searching from `start`; returns (first, second, end)."""
        p1 = s.find("{", start)
        if p1 < 0:
            return None
        first, a1 = self._extract_balanced_brace(s, p1)
        p2 = s.find("{", a1)
        if p2 < 0:
            return None
        second, a2 = self._extract_balanced_brace(s, p2)
        return first, second, a2

    # --- structural splits (each returns None when its construct is absent) ----------------

    def _render_bigop_substack_split(self, latex: str, fs: float) -> Box | None:
        """\\sum_{\\substack{...}^{sup}} / \\prod at brace depth 0 as a stacked multi-row limit."""
        m_sub_op = re.search(r"(\\sum|\\prod)\s*_\s*\{\s*\\substack\s*\{", latex)
        if not m_sub_op or self._find_top_level(latex, m_sub_op.group(1), is_word_cmd=True) != m_sub_op.start():
            return None
        outer_b_start = latex.find("{", m_sub_op.start())
        inner_b_start = latex.find("{", m_sub_op.end() - 1)
        sub_body, _ = self._extract_balanced_brace(latex, inner_b_start)
        _, after_outer = self._extract_balanced_brace(latex, outer_b_start)
        sup_tex = ""
        rest_pos = after_outer
        m_sup = re.match(r"\s*\^\s*(\{[^}]*\}|[a-zA-Z0-9])", latex[after_outer:])
        if m_sup:
            sup_tex = m_sup.group(1).strip("{}")
            rest_pos = after_outer + m_sup.end()
        prefix = self._render_optional_fragment(latex[: m_sub_op.start()], fs)
        op = self._render_bigop_substack(m_sub_op.group(1), sub_body, sup_tex, fs)
        suffix = self._render_optional_fragment(latex[rest_pos:], fs)
        return self._concat_parts([prefix, op, suffix], gap=4.0)

    def _render_env_split(self, latex: str, fs: float) -> Box | None:
        """Nested-safe \\begin{env}...\\end{env} at brace depth 0."""
        b_idx = self._find_top_level(latex, r"\begin{")
        if b_idx < 0:
            return None
        found = self._find_matching_env(latex, b_idx)
        if found is None:
            return None
        env_name, env_body, env_end = found
        prefix = self._render_optional_fragment(latex[:b_idx], fs)
        env = self.render_matrix_env(env_name, env_body, fs)
        suffix = self._render_optional_fragment(latex[env_end:], fs)
        return self._concat_parts([prefix, env, suffix], gap=4.0)

    def _render_brace_split(self, latex: str, fs: float) -> Box | None:
        """\\overbrace{expr}^{sup} / \\underbrace{expr}_{sub} at brace depth 0 (before \\left splits)."""
        for macro_name, is_over in ((r"\overbrace", True), (r"\underbrace", False)):
            box = self._render_single_brace_split(latex, macro_name, is_over, fs)
            if box is not None:
                return box
        return None

    def _render_single_brace_split(self, latex: str, macro_name: str, is_over: bool, fs: float) -> Box | None:
        m_idx = self._find_top_level(latex, macro_name, is_word_cmd=True)
        if m_idx < 0:
            return None
        p_brace = latex.find("{", m_idx)
        if p_brace < 0:
            return None
        expr_tex, after_expr = self._extract_balanced_brace(latex, p_brace)
        lbl_tex = ""
        rest_pos = after_expr
        op_ch = r"\^" if is_over else "_"
        m_lbl = re.match(rf"\s*{op_ch}\s*\{{", latex[after_expr:])
        if m_lbl:
            lbl_tex, rest_pos = self._extract_balanced_brace(latex, after_expr + m_lbl.end() - 1)
        prefix = self._render_optional_fragment(latex[:m_idx], fs)
        brace = self._render_overbrace(expr_tex, lbl_tex, fs) if is_over else self._render_underbrace(expr_tex, lbl_tex, fs)
        suffix = self._render_optional_fragment(latex[rest_pos:], fs)
        return self._concat_parts([prefix, brace, suffix], gap=4.2)

    def _render_left_right_split(self, latex: str, fs: float) -> Box | None:
        """Stretching \\left<d1> ... [\\middle| ...] \\right<d2> delimiters at brace depth 0."""
        lr_idx = self._find_top_level(latex, r"\left", is_word_cmd=True)
        if lr_idx < 0:
            return None
        found_lr = self._find_matching_left_right(latex, lr_idx)
        if found_lr is None:
            return None
        ld, inner_tex, rd, after_rd = found_lr
        prefix = self._render_optional_fragment(latex[:lr_idx], fs)
        db = self._render_delimited(ld, inner_tex, rd, fs)
        m_sup = re.match(r"^\s*\^\s*(\{[^}]*\}|[a-zA-Z0-9])", latex[after_rd:])
        if m_sup:
            db = self._with_delimiter_superscript(db, m_sup.group(1).strip("{}"), fs)
            after_rd += m_sup.end()
        suffix = self._render_optional_fragment(latex[after_rd:], fs)
        return self._concat_parts([prefix, db, suffix], gap=2.6)

    def _with_delimiter_superscript(self, db: Box, sup_tex: str, fs: float) -> Box:
        sb = self.render_latex_fragment(sup_tex, fs * 0.72)
        if not (sb and sb.strokes):
            return db
        sbs = sb.shifted(db.maxx + 1.2 - sb.minx, (db.miny + 2.5) - sb.miny)
        return Box(db.strokes + sbs.strokes, db.minx, min(db.miny, sbs.miny), max(db.maxx, sbs.maxx), max(db.maxy, sbs.maxy), is_block=True)

    def _render_cfrac_split(self, latex: str, fs: float) -> Box | None:
        """Display-size \\cfrac{num}{den} at brace depth 0."""
        cf_idx = self._find_top_level(latex, r"\cfrac", is_word_cmd=True)
        if cf_idx < 0:
            return None
        args = self._two_brace_args(latex, cf_idx)
        if args is None:
            return None
        num_tex, den_tex, a2 = args
        prefix = self._render_optional_fragment(latex[:cf_idx], fs)
        frac = self._render_cfrac(num_tex, den_tex, fs)
        suffix = self._render_optional_fragment(latex[a2:], fs)
        return self._concat_parts([prefix, frac, suffix], gap=3.2)

    def _render_binom_split(self, latex: str, fs: float) -> Box | None:
        """\\binom{n}{k} at brace depth 0."""
        bn_idx = self._find_top_level(latex, r"\binom", is_word_cmd=True)
        if bn_idx < 0:
            return None
        args = self._two_brace_args(latex, bn_idx)
        if args is None:
            return None
        top_tex, bot_tex, a2 = args
        prefix = self._render_optional_fragment(latex[:bn_idx], fs)
        binom = self._render_binom(top_tex, bot_tex, fs)
        suffix = self._render_optional_fragment(latex[a2:], fs)
        return self._concat_parts([prefix, binom, suffix], gap=3.0)

    def _render_xrightarrow_split(self, latex: str, fs: float) -> Box | None:
        """\\xrightarrow{label} at brace depth 0."""
        xr_idx = self._find_top_level(latex, r"\xrightarrow", is_word_cmd=True)
        if xr_idx < 0:
            return None
        p1 = latex.find("{", xr_idx)
        if p1 < 0:
            return None
        lbl_tex, a1 = self._extract_balanced_brace(latex, p1)
        prefix = self._render_optional_fragment(latex[:xr_idx], fs)
        arrow = self._render_xrightarrow(lbl_tex, fs)
        suffix = self._render_optional_fragment(latex[a1:], fs)
        return self._concat_parts([prefix, arrow, suffix], gap=4.0)

    def _render_not_split(self, latex: str, fs: float) -> Box | None:
        """General Feynman slash \\not{X} / \\not X at brace depth 0."""
        n_idx = self._find_top_level(latex, r"\not", is_word_cmd=True)
        if n_idx < 0:
            return None
        m_not = re.match(r"\\not(?:\{([^}]*)\}|\s*(\\[a-zA-Z]+|[a-zA-Z]))", latex[n_idx:])
        if not m_not:
            return None
        inner_not = m_not.group(1) or m_not.group(2)
        prefix = self._render_optional_fragment(latex[:n_idx], fs)
        slashed = self._render_slashed(inner_not, fs)
        suffix = self._render_optional_fragment(latex[n_idx + m_not.end() :], fs)
        return self._concat_parts([prefix, slashed, suffix], gap=1.8)

    def _render_text_run_split(self, latex: str, fs: float) -> Box | None:
        """Prose \\text{...} / plain \\operatorname{...} / \\mathrm{...} runs, rendered as tight English words."""
        for txt_cmd in (r"\text", r"\operatorname", r"\mathrm"):
            tx_idx = self._find_top_level(latex, txt_cmd, is_word_cmd=True)
            if tx_idx < 0:
                continue
            p1 = latex.find("{", tx_idx)
            if p1 < 0:
                continue
            txt_body, a1 = self._extract_balanced_brace(latex, p1)
            if _is_plain_word_run(txt_cmd, txt_body, latex[a1:]):
                return self._render_word_run(latex, tx_idx, a1, txt_body, fs)
        return None

    def _render_word_run(self, latex: str, tx_idx: int, a1: int, txt_body: str, fs: float) -> Box | None:
        # Explicit spacing at either boundary (`x\ \text{ if }\ y`, `\quad`, or spaces inside
        # the braces) becomes a real word gap; it is stripped from the math fragments because
        # a dangling `\ ` is a mathtext parse error and ink-aligned concat would drop it anyway.
        word_gap = max(5.2, fs * 0.52)
        left_tex = latex[:tx_idx]
        right_tex = latex[a1:]
        m_l = re.search(_WORD_SPACING_PATTERN + "$", left_tex)
        m_r = re.match(_WORD_SPACING_PATTERN, right_tex)
        space_left = bool(m_l and m_l.group(0).strip()) or txt_body.startswith(" ")
        space_right = bool(m_r and m_r.group(0).strip()) or txt_body.endswith(" ")
        if m_l:
            left_tex = left_tex[: m_l.start()]
        if m_r:
            right_tex = right_tex[m_r.end() :]
        parts: list[Box] = []
        gaps: list[float] = []
        left = self._render_optional_fragment(left_tex, fs)
        if left is not None:
            parts.append(left)
            gaps.append(word_gap if space_left else 2.2)
        parts.append(self._render_text_box(txt_body, fs))
        right = self._render_optional_fragment(right_tex, fs)
        if right is not None:
            gaps.append(word_gap if space_right else 2.2)
            parts.append(right)
        return self._concat_boxes(parts, gaps=gaps)

    def _render_frac_with_macros_split(self, latex: str, fs: float) -> Box | None:
        """\\frac{num}{den} whose body holds \\left, \\not, \\begin, \\binom or \\cfrac: render as a nested fraction."""
        fr_idx = self._find_top_level(latex, r"\frac", is_word_cmd=True)
        if fr_idx < 0 or not any(tok in latex[fr_idx:] for tok in (r"\left", r"\not", r"\begin{", r"\binom", r"\cfrac")):
            return None
        args = self._two_brace_args(latex, fr_idx)
        if args is None:
            return None
        num_tex, den_tex, a2 = args
        prefix = self._render_optional_fragment(latex[:fr_idx], fs)
        frac = self._render_cfrac(num_tex, den_tex, fs * 0.94)
        suffix = self._render_optional_fragment(latex[a2:], fs)
        return self._concat_parts([prefix, frac, suffix], gap=3.2)


def _word_gap_spaces(tex: str) -> str:
    """Literal spaces between word characters vanish in mathtext (TeX math semantics), which merges prose
    words ("bit falling edge" renders as one blob). Re-emit those as explicit space commands the Hlist
    placer honors, but ONLY at prose boundaries: the word before the space must be a >=3-letter word and
    the next character a letter. Formula adjacencies (single-letter variables, dx dy, operator spacing)
    keep TeX math semantics untouched, so the golden corpus must not move."""
    if " " not in tex:
        return tex
    toks = re.findall(r"\\[a-zA-Z]+|\\.|[^\\]", tex, flags=re.S)
    out: list[str] = []
    i = 0
    text_depth = 0  # >0 while inside a \text{...} argument
    pending_text = False
    while i < len(toks):
        tok = toks[i]
        if tok == r"\text":
            pending_text = True
            out.append(tok)
            i += 1
            continue
        if pending_text and tok == "{":
            text_depth = 1
            pending_text = False
            out.append(tok)
            i += 1
            continue
        if text_depth:
            if tok == "{":
                text_depth += 1
            elif tok == "}":
                text_depth -= 1
            out.append(tok)
            i += 1
            continue
        if tok == " ":
            j = i
            while j < len(toks) and toks[j] == " ":
                j += 1
            prev = out[-1] if out else ""
            nxt = toks[j] if j < len(toks) else ""
            _joined = "".join(out)
            _prev_word = re.search(r"[A-Za-z]+$", _joined)
            if prev and not prev.startswith("\\") and _prev_word and len(_prev_word.group(0)) >= 3 and nxt[:1].isalpha():
                out.append("\\ \\ ")  # two honored space boxes: ink gap ~ the \text path's word gap
            else:
                out.append(" ")  # keep the delimiter: dropping it merges e.g. \Phi d into \Phid (unknown symbol)
            i = j
            continue
        out.append(tok)
        i += 1
    return "".join(out)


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
    stats: dict | None = None,
    layout=None,
):
    """
    `layout`: optional layout_stats.LayoutBank — applies the user's measured spacing/size/script residuals
    (layout_apply) to the rendered fragment before page placement.

    Top-level driver: renders `latex` via recursive TeX-Box AST, applies subtle natural baseline
    wave & right-margin auto-fit guard, and returns `(strokes, (minx, miny, maxx, maxy), height)`.
    """
    engine = TeXBoxRenderer(bank, rng=rng, page_idx=page_idx, base_fs=fontsize)
    b = engine.render_latex_fragment(_word_gap_spaces(latex), fontsize)
    if b is None or not b.strokes:
        return [], (start_x, baseline_y - fontsize, start_x, baseline_y), fontsize
    if layout is not None:
        sts = _apply_layout(b.strokes, layout, fontsize, report=stats.setdefault("layout", {}) if stats is not None else None, rng=rng)
        b = Box(sts, *ink_bbox(sts))
    hooked = _apply_hooks(b.strokes, fontsize, rng)
    if hooked is not b.strokes:
        b = Box(hooked, *ink_bbox(hooked))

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

    # Right-margin auto-fit guard (with Constant-Nib width compensation!)
    cur_w = maxx - start_x
    if cur_w > max_width and cur_w > 1.0:
        sf = max_width / cur_w
        if stats is not None:
            stats["scale"] = sf
        w_comp = sf**0.45
        all_strokes = [{**scale_stroke_xy(st, sf, start_x, baseline_y), "width": float(st.get("width", 0.56)) * w_comp} for st in all_strokes]
        minx = start_x + (minx - start_x) * sf
        maxx = start_x + (maxx - start_x) * sf
        miny = baseline_y + (miny - baseline_y) * sf
        maxy = baseline_y + (maxy - baseline_y) * sf

    return all_strokes, (minx, miny, maxx, maxy), maxy - miny
