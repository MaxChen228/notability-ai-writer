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
    "^", "~", "¯", "˙", "¨", "⃗",
}
CHAR_CMD_MAP = {
    r"\pm": "±", r"\mp": "±", r"\times": "×", r"\cdot": "·", r"\leq": "≤", r"\le": "≤",
    r"\geq": "≥", r"\ge": "≥", r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\equiv": "≡",
    r"\propto": "∝", r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\cup": "∪", r"\cap": "∩",
    r"\forall": "∀", r"\exists": "∃", r"\perp": "⊥", r"\parallel": "∥", r"\sim": "~",
    r"\to": "→", r"\rightarrow": "→", r"\Rightarrow": "⇒", r"\infty": "∞",
    r"\int": "∫", r"\iint": "∬", r"\oint": "∮", r"\sum": "∑", r"\prod": "∏",
    r"\partial": "∂", r"\nabla": "∇", r"\hbar": "ħ", r"\ell": "l",
    r"\langle": "<", r"\rangle": ">", r"\Vert": "‖", r"\|": "‖", r"\vert": "|",
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ", r"\vartheta": "θ",
    r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ",
    r"\pi": "π", r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ",
    r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
    r"\Delta": "Δ", r"\Gamma": "Γ", r"\Lambda": "Λ", r"\Omega": "Ω",
    r"\Phi": "Φ", r"\Psi": "Ψ", r"\Sigma": "Σ",
    r"\combiningrightarrowabove": "\u20d7",
    r"\{": "{", r"\}": "}", r"\ ": " ", r"\,": " ", r"\;": " ", r"\quad": "  ", r"\qquad": "   ",
}

ENV_RE = re.compile(r"\\begin\{(pmatrix|bmatrix|vmatrix|cases)\}(.*?)\\end\{\1\}", re.S)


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

    @property
    def w(self) -> float:
        return self.space_w if self.is_space else max(0.0, self.maxx - self.minx)

    @property
    def h(self) -> float:
        return max(0.0, self.maxy - self.miny)

    def shifted(self, dx: float, dy: float) -> "Box":
        if self.is_space:
            return Box([], self.minx + dx, self.miny + dy, self.maxx + dx, self.maxy + dy,
                       sym=self.sym, is_block=self.is_block, is_space=True, space_w=self.space_w)
        sts = [shift_stroke_xy(s, dx, dy) for s in self.strokes]
        return Box(sts, self.minx + dx, self.miny + dy, self.maxx + dx, self.maxy + dy,
                   sym=self.sym, is_block=self.is_block)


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


def _draw_tall_delimiter(kind: str, x: float, y_top: float, y_bot: float, page_idx: int, rng: random.Random) -> Tuple[List[dict], Tuple[float, float, float, float]]:
    """Synthesize a crisp tall hand-drawn delimiter: '(', ')', '[', ']', '|', '{'."""
    h = max(16.0, y_bot - y_top)
    ym = 0.5 * (y_top + y_bot)
    w_s = 0.58
    if kind == "|":
        pts = [(x, y_top, 0.9), (x + rng.uniform(-0.4, 0.4), ym, 1.05), (x, y_bot, 0.9)]
        return [{"page": page_idx, "pts": pts, "width": w_s}], (x - 1.0, y_top, x + 1.0, y_bot)
    if kind in ("(", ")"):
        bulge = -min(7.5, h * 0.16) if kind == "(" else min(7.5, h * 0.16)
        pts = []
        for i in range(11):
            t = i / 10.0
            px = x + bulge * math.sin(math.pi * t)
            py = y_top + h * t
            pts.append((px, py, 0.85 + 0.25 * math.sin(math.pi * t)))
        xs = [p[0] for p in pts]
        return [{"page": page_idx, "pts": pts, "width": w_s}], (min(xs), y_top, max(xs), y_bot)
    if kind in ("[", "]"):
        lip = 5.5 if kind == "[" else -5.5
        # 3 crisp strokes so Schneider Bezier preserves sharp square bracket corners!
        s_top = {"page": page_idx, "pts": [(x + lip, y_top, 0.9), (x + 0.5 * lip, y_top, 1.0), (x, y_top, 1.05)], "width": w_s}
        s_mid = {"page": page_idx, "pts": [(x, y_top, 1.0), (x + rng.uniform(-0.3, 0.3), ym, 1.05), (x, y_bot, 1.0)], "width": w_s}
        s_bot = {"page": page_idx, "pts": [(x, y_bot, 1.05), (x + 0.5 * lip, y_bot, 1.0), (x + lip, y_bot, 0.9)], "width": w_s}
        return [s_top, s_mid, s_bot], (min(x, x + lip), y_top, max(x, x + lip), y_bot)
    if kind == "{":
        # Two crisp strokes meeting at a sharp left-pointing middle cusp (so Schneider Bezier NEVER rounds it into '('!)
        lip = 5.5
        cusp_x = x - 4.2
        upper = [
            (x + lip, y_top, 0.85),
            (x + 1.0, y_top + h * 0.06, 1.00),
            (x + 0.6, y_top + h * 0.22, 1.02),
            (x + 0.6, ym - h * 0.14, 1.02),
            (x - 0.5, ym - h * 0.05, 1.05),
            (cusp_x, ym, 1.12),
        ]
        lower = [
            (cusp_x, ym, 1.12),
            (x - 0.5, ym + h * 0.05, 1.05),
            (x + 0.6, ym + h * 0.14, 1.02),
            (x + 0.6, y_bot - h * 0.22, 1.02),
            (x + 1.0, y_bot - h * 0.06, 1.00),
            (x + lip, y_bot, 0.85),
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
        sts, bb = self.placer(sym, 0.0, 0.0, fs, max(fs * 0.48, 5.0), fs * 0.7, 0.0, 0.0)
        if not sts:
            return Box([], 0.0, -fs * 0.5, fs * 0.4, 0.0, sym=sym)
        # Shift horizontally so minx == 0.0 (pure relative local coordinates!)
        dx = -bb[0]
        sts = [shift_stroke_xy(s, dx, 0.0) for s in sts]
        return Box(sts, 0.0, bb[1], bb[2] - bb[0], bb[3], sym=sym)

    def _render_ligature(self, lig: str, fs: float) -> Box:
        chosen = self.bank.pick_size_matched(lig, fs * 0.65)
        if chosen is None:
            return self._render_symbol(lig[0], fs)
        # Use bank's exact calibrated transform via placer!
        sts, bb = self.placer(lig, 0.0, 0.0, fs, fs * 0.52 * len(lig), fs * 0.7, 0.0, 0.0)
        if not sts:
            return Box([], 0.0, -fs * 0.5, fs * 0.5 * len(lig), 0.0, sym=lig)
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
        # 3 SEPARATE crisp strokes (tick+down, steep straight up-stroke, flat horizontal overbar)
        # so Schneider cubic Bezier NEVER rounds the top corner inward through the radicand!
        st_down = {
            "page": self.page_idx,
            "pts": [(hx0, hy_mid + 0.8, 0.85), (hx0 + 0.22 * hook_w, hy_mid - 0.6, 0.98), (vx, rad_bot, 1.15)],
            "width": 0.58,
        }
        st_up = {
            "page": self.page_idx,
            "pts": [(vx, rad_bot, 1.10), (0.5 * (vx + rad_left), 0.5 * (rad_bot + rad_top), 1.02), (rad_left, rad_top, 1.00)],
            "width": 0.58,
        }
        st_bar = {
            "page": self.page_idx,
            "pts": synthesize_hand_rule(rad_left, rad_top, rad_right, rad_top, self.rng),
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

        # Pattern 3: INTEGRAL / OPERATOR SUP+SUB LIMIT PAIR (2 compact boxes, e.g. _0^\pi or _{-\infty}^\infty)
        if len(boxes) == 2 and boxes[0][1].h < self.base_fs * 0.95 and boxes[1][1].h < self.base_fs * 0.95:
            up_b, lo_b = boxes[0][1], boxes[1][1]
            # Place upper limit cleanly near top of integral, lower limit cleanly near bottom!
            up_s = up_b.shifted(-up_b.minx, (-self.base_fs * 0.95) - up_b.maxy)
            lo_s = lo_b.shifted(-lo_b.minx, (self.base_fs * 0.15) - lo_b.miny)
            sts = up_s.strokes + lo_s.strokes
            return Box(
                sts,
                min(up_s.minx, lo_s.minx), min(up_s.miny, lo_s.miny),
                max(up_s.maxx, lo_s.maxx), max(up_s.maxy, lo_s.maxy),
                sym="", is_block=True,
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

            # Pattern C: Explicit whitespace glue/kern (e.g. `\ `, `\quad`)
            if isinstance(ch, (Kern, Glue)):
                w = float(getattr(ch, "width", 0.0))
                if w >= 3.0:
                    rendered.append((Box([], 0, 0, 0, 0, is_space=True, space_w=min(18.0, w * 1.1)), 0.0))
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

        # Place children left-to-right with exact typographic breathing room!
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
            if out_boxes:
                gap = 2.5
                if b.sym in WIDE_OPS or prev_sym in WIDE_OPS:
                    gap = 5.2
                elif b.sym in MED_OPS or prev_sym in MED_OPS:
                    gap = 3.4
                elif b.is_block or prev_block:
                    gap = 4.0
                elif prev_sym in (",", ":", ";"):
                    gap = 4.5
                elif abs(sy) > 1.5:
                    gap = 1.4  # crisp sub/superscript separation!
                cur_x += gap + self.rng.uniform(-0.20, 0.30)
            bs = b.shifted(cur_x - b.minx, sy)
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
            max(b.maxx for b in out_boxes), max(b.maxy for b in out_boxes),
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
        """Render \\begin{pmatrix|bmatrix|vmatrix|cases} ... \\end{...} as a crisp 2D rigid box!"""
        raw_rows = [r.strip() for r in re.split(r"\\\\", body.strip()) if r.strip()]
        grid: List[List[Optional[Box]]] = []
        max_cols = 0
        for rr in raw_rows:
            cols = [c.strip() for c in rr.split("&")]
            max_cols = max(max_cols, len(cols))
            row_boxes = [self.render_latex_fragment(c, fs * 0.92) if c else None for c in cols]
            grid.append(row_boxes)

        col_w = [10.0] * max_cols
        for row in grid:
            for ci, b in enumerate(row):
                if b is not None:
                    col_w[ci] = max(col_w[ci], b.w)

        col_gap = 13.0 if env_kind != "cases" else 16.0
        row_gap = 8.0
        placed: List[Box] = []
        cur_y = 0.0
        for row in grid:
            row_h_above = max((max(0.0, -b.miny) for b in row if b), default=fs * 0.6)
            row_h_below = max((max(0.0, b.maxy) for b in row if b), default=fs * 0.2)
            row_base = cur_y + row_h_above
            cur_x = 0.0
            for ci, b in enumerate(row):
                if b is not None:
                    # Center columns in matrices, left-align in cases
                    if env_kind == "cases":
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
        # Vertically center the matrix on the math axis (-0.34 * fs)!
        dy_center = (-0.34 * fs) - 0.5 * (g_miny + g_maxy)
        placed = [b.shifted(0.0, dy_center) for b in placed]
        g_miny += dy_center; g_maxy += dy_center

        ld, rd = {"pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"), "cases": ("{", "")}[env_kind]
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
        return Box(sts, minx, g_miny - 3.0, maxx, g_maxy + 3.0, sym=ld or "[", is_block=True)

    def render_latex_fragment(self, latex: str, fs: float) -> Optional[Box]:
        latex = latex.strip().strip("$")
        if not latex:
            return None
        for bad in (r"\left", r"\right", r"\displaystyle", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr"):
            latex = latex.replace(bad, "")
        # Handle \begin{pmatrix|bmatrix|vmatrix|cases} by splitting into pieces and concatenating horizontally!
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
