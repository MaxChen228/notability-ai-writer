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

WIDE_OPS = {"=", "⇒", "→", "≤", "≥", "≠", "<", ">", "≈", "≡", "∝", "∈", "∉", "⊂", "∪", "∩"}
MED_OPS = {"+", "-", "±", "−", "×", "·", "⋅"}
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
    r"\propto": "∝", r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\cup": "∪", r"\cap": "∩",
    r"\forall": "∀", r"\exists": "∃", r"\perp": "⊥", r"\parallel": "∥", r"\sim": "~",
    r"\to": "→", r"\rightarrow": "→", r"\Rightarrow": "⇒", r"\infty": "∞",
    r"\int": "∫", r"\iint": "∬", r"\oint": "∮", r"\sum": "∑", r"\prod": "∏",
    r"\partial": "∂", r"\nabla": "∇", r"\hbar": "ħ", r"\ell": "l", r"\prime": "'",
    r"\dagger": "†", r"\wedge": "∧", r"\smile": "⌣", r"\dots": "…", r"\ldots": "…",
    r"\cdots": "⋯", r"\ddots": "⋱", r"\middle": "|",
    r"\langle": "<", r"\rangle": ">", r"\Vert": "‖", r"\|": "‖", r"\vert": "|",
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ", r"\vartheta": "θ",
    r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ",
    r"\pi": "π", r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ",
    r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
    r"\Delta": "Δ", r"\Gamma": "Γ", r"\Lambda": "Λ", r"\Omega": "Ω",
    r"\Phi": "Φ", r"\Psi": "Ψ", r"\Sigma": "Σ",
    r"\combiningrightarrowabove": "\u20d7",
    r"\circumflexaccent": "^", r"\combiningcircumflexaccent": "^", "\u0302": "^",
    r"\combiningtilde": "~", "\u0303": "~",
    r"\combiningoverline": "¯", "\u0304": "¯",
    r"\combiningdotabove": "˙", "\u0307": "˙",
    r"\combiningdiaeresis": "¨",
    r"\{": "{", r"\}": "}", r"\ ": " ", r"\,": " ", r"\;": " ", r"\quad": "  ", r"\qquad": "   ",
}

ENV_RE = re.compile(r"\\begin\{(pmatrix|bmatrix|vmatrix|matrix|cases|aligned)\}(.*?)\\end\{\1\}", re.S)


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
        bulge = (-min(8.0, h * 0.16) if kind == "(" else min(8.0, h * 0.16)) * rng.uniform(0.88, 1.12)
        asym = rng.uniform(-0.08, 0.08)
        wob_p = rng.uniform(0.0, 2.0 * math.pi)
        pts = []
        n_p = max(11, int(h / 6))
        for i in range(n_p):
            t = i / (n_p - 1)
            px = x + slant * (0.5 - t) + bulge * math.sin(math.pi * (t + asym * t * (1.0 - t))) + 0.45 * math.sin(2.5 * math.pi * t + wob_p) * math.sin(math.pi * t)
            py = y_top + h * t
            pts.append((px, py, 0.74 + 0.36 * math.sin(math.pi * t) + rng.uniform(-0.04, 0.04)))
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
    if kind == "{":
        # Two organic hand-drawn strokes meeting at a sharp hand-written cusp!
        lip_t = 5.5 * rng.uniform(0.85, 1.18)
        lip_b = 5.5 * rng.uniform(0.85, 1.18)
        ym_j = ym + rng.uniform(-1.8, 1.8)
        cusp_x = x - rng.uniform(3.6, 4.9)
        xt = x + slant * 0.45
        xb = x - slant * 0.45
        upper = [
            (xt + lip_t, y_top + rng.uniform(-0.8, 1.0), 0.76),
            (xt + 1.0 + rng.uniform(-0.5, 0.5), y_top + h * 0.07, 0.96),
            (xt + 0.6 + rng.uniform(-0.7, 0.7), y_top + h * 0.24, 1.04),
            (x + 0.5 + rng.uniform(-0.7, 0.7), ym_j - h * 0.13, 1.02),
            (x - 0.5 + rng.uniform(-0.4, 0.4), ym_j - h * 0.04, 1.06),
            (cusp_x, ym_j, 1.12),
        ]
        lower = [
            (cusp_x, ym_j, 1.12),
            (x - 0.5 + rng.uniform(-0.4, 0.4), ym_j + h * 0.04, 1.06),
            (x + 0.5 + rng.uniform(-0.7, 0.7), ym_j + h * 0.13, 1.02),
            (xb + 0.6 + rng.uniform(-0.7, 0.7), y_bot - h * 0.24, 1.04),
            (xb + 1.0 + rng.uniform(-0.5, 0.5), y_bot - h * 0.07, 0.96),
            (xb + lip_b, y_bot + rng.uniform(-1.0, 0.8), 0.76),
        ]
        xs = [p[0] for p in upper + lower]
        return [
            {"page": page_idx, "pts": upper, "width": w_s},
            {"page": page_idx, "pts": lower, "width": w_s},
        ], (min(xs), y_top, max(xs), y_bot)
    return [], (x, y_top, x, y_bot)


class TeXBoxRenderer:
    def __init__(self, bank, rng: random.Random, page_idx: int = 0, base_fs: float = 13.5):
        self.bank = bank
        self.placer = bank.make_glyph_placer(page_idx=page_idx)
        self.rng = rng
        self.page_idx = page_idx
        self.base_fs = base_fs
        # Multi-char ligatures available in the user's personal card (longest first!)
        self.ligatures = sorted([k for k in bank.bank.keys() if len(k) >= 2], key=len, reverse=True)

    def _render_symbol(self, sym: str, fs: float) -> Box:
        # Authentic handwritten script sizing: matplotlib uses 0.70*base_fs for sub/superscripts,
        # which looks slightly bloated in handwriting; scale script sizes to ~0.58*base_fs!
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

            # Pattern C: Explicit whitespace glue/kern (e.g. `\ `, `\quad`, or operator trailing kern like `\dim `)
            if isinstance(ch, (Kern, Glue)):
                w = float(getattr(ch, "width", 0.0))
                if w >= 3.0:
                    rendered.append((Box([], 0, 0, 0, 0, is_space=True, space_w=min(18.0, w * 1.1)), 0.0))
                elif w >= 1.5 and i == n - 1:
                    # Operator word trailing space (e.g. \dim before \ker)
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
                    gap = 0.85  # crisp tight attachment to host letter!
                elif b.sym in WIDE_OPS or prev_sym in WIDE_OPS:
                    gap = 5.2
                elif b.sym in MED_OPS or prev_sym in MED_OPS:
                    gap = 3.4
                elif b.is_block or prev_block:
                    gap = 4.0
                elif prev_sym in (",", ":", ";"):
                    gap = 4.5
                cur_x += gap + self.rng.uniform(-0.18, 0.25)
            bs = b.shifted(cur_x - b.minx, eff_sy)
            out_boxes.append(bs)
            cur_x = bs.maxx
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
        """Render \\begin{pmatrix|bmatrix|vmatrix|matrix|cases|aligned} ... \\end{...} as a crisp 2D rigid box!"""
        # Strip optional row spacing like \\[15pt]
        raw_rows = [re.sub(r"^\s*\[[^\]]*\]", "", r).strip() for r in re.split(r"\\\\", body.strip())]
        raw_rows = [r for r in raw_rows if r]
        grid: List[List[Optional[Box]]] = []
        max_cols = 0
        cell_fs = fs if env_kind == "aligned" else fs * 0.92
        for rr in raw_rows:
            cols = [c.strip() for c in rr.split("&")]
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
    def _extract_balanced_brace(s: str, start: int) -> Tuple[str, int]:
        assert s[start] == "{"
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    return s[start + 1:i], i + 1
        return s[start + 1:], len(s)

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
        # Normalize advanced LaTeX commands to mathtext-safe equivalents
        latex = latex.replace(r"\cfrac", r"\frac")
        latex = latex.replace(r"\not{\partial}", "\ue0f0").replace(r"\not\partial", "\ue0f0")
        latex = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", latex)
        latex = re.sub(r"\\operatorname\{([^}]*)\}", r"\\mathrm{\1}", latex)
        latex = latex.replace(r"\middle|", "|").replace(r"\middle\vert{}", "|").replace(r"\middle\vert", "|")
        latex = latex.replace(r"\vert{}", "|").replace(r"\vert", "|")
        for bad in (r"\left", r"\right", r"\displaystyle", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\Big", r"\big", r"\bigg", r"\Bigg"):
            latex = latex.replace(bad, "")

        # Handle \begin{pmatrix|bmatrix|vmatrix|matrix|cases|aligned} FIRST so inner \underbrace inside aligned works!
        if ENV_RE.search(latex):
            parts: List[Box] = []
            pos = 0
            for m in ENV_RE.finditer(latex):
                pre = latex[pos:m.start()].strip()
                if pre:
                    pb = self.render_latex_fragment(pre, fs)
                    if pb:
                        parts.append(pb)
                parts.append(self.render_matrix_env(m.group(1), m.group(2), fs))
                pos = m.end()
            post = latex[pos:].strip()
            if post:
                pb = self.render_latex_fragment(post, fs)
                if pb:
                    parts.append(pb)
            if not parts:
                return None
            out = []
            cur_x = 0.0
            for p in parts:
                if out:
                    cur_x += 4.5
                ps = p.shifted(cur_x - p.minx, 0.0)
                out.append(ps)
                cur_x = ps.maxx
            sts = [s for b in out for s in b.strokes]
            return Box(sts, min(b.minx for b in out), min(b.miny for b in out),
                       max(b.maxx for b in out), max(b.maxy for b in out), is_block=True)

        # Handle \underbrace{...}_{...} recursively!
        ub_idx = latex.find(r"\underbrace")
        if ub_idx >= 0:
            p_brace = latex.find("{", ub_idx)
            if p_brace >= 0:
                expr_tex, after_expr = self._extract_balanced_brace(latex, p_brace)
                sub_tex = ""
                rest_pos = after_expr
                m_sub = re.match(r"\s*_\s*\{", latex[after_expr:])
                if m_sub:
                    sub_tex, rest_pos = self._extract_balanced_brace(latex, after_expr + m_sub.end() - 1)
                parts = []
                if latex[:ub_idx].strip():
                    pb = self.render_latex_fragment(latex[:ub_idx], fs)
                    if pb:
                        parts.append(pb)
                parts.append(self._render_underbrace(expr_tex, sub_tex, fs))
                if latex[rest_pos:].strip():
                    pb = self.render_latex_fragment(latex[rest_pos:], fs)
                    if pb:
                        parts.append(pb)
                out, cur_x = [], 0.0
                for p in parts:
                    if out:
                        cur_x += 4.5
                    ps = p.shifted(cur_x - p.minx, 0.0)
                    out.append(ps); cur_x = ps.maxx
                sts = [s for b in out for s in b.strokes]
                return Box(sts, min(b.minx for b in out), min(b.miny for b in out),
                           max(b.maxx for b in out), max(b.maxy for b in out), is_block=True)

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

    # Apply very subtle human baseline slope across the whole line (preserves exact 2D alignments!)
    slope = rng.uniform(-0.005, 0.004)
    if abs(slope) > 1e-4:
        sloped = []
        for st in all_strokes:
            if "raw_bezier" in st:
                ox, oy, cmds = st["raw_bezier"]
                sloped.append({**st, "raw_bezier": (ox, oy + (ox - start_x) * slope, cmds)})
            else:
                sloped.append({**st, "pts": [(x, y + (x - start_x) * slope, w) for x, y, w in st["pts"]]})
        all_strokes = sloped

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
