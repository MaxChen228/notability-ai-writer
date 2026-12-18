"""
prose_engine.py — Full-Document Mixed English Prose + Inline Math + Display Equations Handwriting Engine.

Designed for Benchmark #2 (transcribing entire STEM papers into authentic personal handwriting):
  - Greedily fuses all 30 real 10x Apple Pencil English ligatures (ing, the, and, ion, for, mod,
    th, he, in, er, an, re, on, at, en, nd, ti, es, or, te, of, ed, is, it, al, ar, st, to, nt, ng).
  - Silhouette-based optical kerning within words + natural word-level rhythm & spacing.
  - Optional subtle C1 tangent hair-stroke bridges (entry/exit co-articulation) between compatible
    consecutive lowercase letters inside fast handwritten words.
  - Seamless inline `$...$` math integration sharing the exact same baseline & correlated wrist drift.
  - Automatic line wrapping & multi-page pagination with headings, paragraphs, theorem/proof blocks,
    and display `$$...$$` equations.
"""

import logging
import math
import random
import re
from typing import Any

from notability_ai.handwriting.strokes import shift_stroke_xy, synthesize_hand_rule
from notability_ai.handwriting.tex_box_engine import Box, TeXBoxRenderer, layout_latex_line_texbox, optical_x_target

# Lowercase letters that naturally accept quick cursive exit->entry hair-strokes
CURSIVE_EXIT = set("acdehiklmnrtu")
CURSIVE_ENTRY = set("aceimnorstuvwx")


def _stroke_end_point(box: Box) -> tuple[float, float] | None:
    if not box.strokes:
        return None
    st = box.strokes[-1]
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        if not cmds:
            return None
        last = cmds[-1]
        if last[0] == "C":
            return ox + last[5], oy + last[6]
        return ox + last[1], oy + last[2]
    if "pts" in st and st["pts"]:
        return st["pts"][-1][0], st["pts"][-1][1]
    return None


def _stroke_start_point(box: Box) -> tuple[float, float] | None:
    if not box.strokes:
        return None
    st = box.strokes[0]
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        if not cmds:
            return None
        first = cmds[0]
        return ox + first[1], oy + first[2]
    if "pts" in st and st["pts"]:
        return st["pts"][0][0], st["pts"][0][1]
    return None


_Tok = tuple[str, str, Box, bool]  # (kind 'word'|'math', source text, rendered box, attached to previous token)
_PUNCT_TOKENS = frozenset({".", ",", ";", ":", "!", "?", ")", "]", "}"})


def _wrist_drift(x: float, start_x: float, slope: float, amp: float, phase: float) -> float:
    dx = x - start_x
    return dx * slope + amp * math.sin(dx / 92.0 + phase)


def _group_width(grp: list[_Tok]) -> float:
    w = 0.0
    for gi, (_, _, gb, _) in enumerate(grp):
        w += gb.w + (1.3 if gi > 0 else 0.0)
    return w


def _group_nonbreaking(rendered: list[_Tok]) -> list[list[_Tok]]:
    """Attached tokens (e.g. `$pos$` + `:`) form one group so punctuation never wraps alone."""
    groups: list[list[_Tok]] = []
    for tok in rendered:
        if tok[3] and groups:
            groups[-1].append(tok)
        else:
            groups.append([tok])
    return groups


def _wrap_groups(groups: list[list[_Tok]], max_width: float, word_gap: float) -> list[list[_Tok]]:
    """Greedy line breaking over non-breaking groups."""
    lines_toks: list[list[_Tok]] = []
    cur_line: list[_Tok] = []
    cur_w = 0.0
    for grp in groups:
        gw = _group_width(grp)
        add_w = gw + (word_gap if cur_line else 0.0)
        if cur_line and cur_w + add_w > max_width:
            lines_toks.append(cur_line)
            cur_line = list(grp)
            cur_w = gw
        else:
            cur_line.extend(grp)
            cur_w += add_w
    if cur_line:
        lines_toks.append(cur_line)
    return lines_toks


def _token_gap(toks: list[_Tok], ti: int, word_gap: float) -> float:
    """Horizontal gap before token `ti` within a line."""
    kind, val, _, attach_prev = toks[ti]
    if attach_prev:
        # Tightly attached punctuation directly after inline math (e.g. `$pos$:`, `$x$,`)
        return 1.25
    if kind == "word" and val in _PUNCT_TOKENS:
        # Explicit punctuation check only (NEVER collapses short words like '1', 'a', 'I' in 'Lemma 1'!)
        return 1.35
    return word_gap * (1.12 if (kind == "math" or toks[ti - 1][0] == "math") else 1.0)


log = logging.getLogger(__name__)


class ProseHandwritingEngine:
    def __init__(self, bank, rng: random.Random, page_idx: int = 0, base_fs: float = 11.5):
        self.bank = bank
        self.rng = rng
        self.page_idx = page_idx
        self.base_fs = base_fs
        self.tex = TeXBoxRenderer(bank, rng=rng, page_idx=page_idx, base_fs=base_fs)

    def _render_plain_char(self, ch: str, fs: float, in_word: bool = True) -> Box:
        """Render a single English prose character; every letter (including L) comes from the user's card."""
        if ch == '"':
            # Crisp hand-drawn double quote
            p1 = self.tex._render_symbol("'", fs * 0.95)
            p2 = self.tex._render_symbol("'", fs * 0.95).shifted(p1.w + 1.2, 0.0)
            return Box(p1.strokes + p2.strokes, p1.minx, min(p1.miny, p2.miny), p2.maxx, max(p1.maxy, p2.maxy), sym='"')
        if ch == "—":
            pts = synthesize_hand_rule(0.0, -0.34 * fs, fs * 0.95, -0.34 * fs, self.rng)
            return Box([{"page": self.page_idx, "pts": pts, "width": 0.50}], 0.0, -0.40 * fs, fs * 0.95, -0.28 * fs, sym="—")
        if ch == "–":
            pts = synthesize_hand_rule(0.0, -0.34 * fs, fs * 0.62, -0.34 * fs, self.rng)
            return Box([{"page": self.page_idx, "pts": pts, "width": 0.50}], 0.0, -0.40 * fs, fs * 0.62, -0.28 * fs, sym="–")
        if ch in ("“", "”"):
            return self._render_plain_char('"', fs, in_word=False)
        if ch in ("’", "‘"):
            return self.tex._render_symbol("'", fs * 0.95)
        return self.tex._render_symbol(ch, fs)

    def render_word(self, word: str, fs: float) -> Box:
        """
        Render a single English word with:
          1. Greedy 10x English ligature fusion (ing, the, and, ion, for, mod, th, he, in, er, ...).
          2. Silhouette-based optical kerning within the word.
          3. Subtle word-level rhythm (gentle micro-drift + occasional faint C1 co-articulation bridge).
        """
        out_boxes: list[Box] = []
        bridge_strokes: list[dict[str, Any]] = []
        cur_x = 0.0
        i = 0
        n = len(word)
        word_is_mixed = any(c.islower() for c in word)
        prev_last_ch = ""
        # Smooth AR(1) baseline micro-flow within the word (eliminates high-frequency letter-by-letter bounce!)
        word_dy = self.rng.uniform(-0.15, 0.15)

        while i < n:
            matched_lig = None
            for lig in self.tex.english_ligatures:
                if word.startswith(lig, i):
                    matched_lig = lig
                    break
            if matched_lig is not None:
                cb = self.tex._render_ligature(matched_lig, fs)
                first_ch, last_ch = matched_lig[0], matched_lig[-1]
                step = len(matched_lig)
            else:
                ch = word[i]
                cb = self._render_plain_char(ch, fs, in_word=word_is_mixed)
                first_ch = last_ch = ch
                step = 1

            # Correlated low-frequency within-word baseline micro-flow
            word_dy = max(-0.32, min(0.32, 0.68 * word_dy + self.rng.uniform(-0.12, 0.12)))
            micro_dy = word_dy
            if out_boxes:
                if first_ch in "-–—" or prev_last_ch in "-–—":
                    # Never tuck hyphens into neighboring letters (preserves four-dimensional, Stress-Energy!)
                    cur_x = out_boxes[-1].maxx + 1.55 + self.rng.uniform(-0.10, 0.14)
                else:
                    if first_ch in ".,;:!?)']\"":
                        base_gap = 0.65
                    elif prev_last_ch in '([{"':
                        base_gap = 0.85
                    else:
                        # Tight cohesive intra-word optical kerning without colliding letters (e.g. 'ra' in 'rate')!
                        base_gap = 1.02
                    opt_x = optical_x_target(out_boxes[-1], cb, micro_dy, base_gap, mode="prose")
                    cur_x = opt_x + self.rng.uniform(-0.08, 0.10)
            bs = cb.shifted(cur_x - cb.minx, micro_dy)

            # Physical co-articulation hair-stroke bridge between compatible lowercase neighbors (~28% probability)
            if out_boxes and prev_last_ch in CURSIVE_EXIT and first_ch in CURSIVE_ENTRY and self.rng.random() < 0.28:
                p_end = _stroke_end_point(out_boxes[-1])
                p_start = _stroke_start_point(bs)
                if p_end and p_start:
                    dx_b = p_start[0] - p_end[0]
                    dy_b = p_start[1] - p_end[1]
                    dist_b = math.hypot(dx_b, dy_b)
                    if 0.6 <= dx_b <= 4.2 and abs(dy_b) <= 3.6 and dist_b <= 4.8:
                        mid_x = 0.5 * (p_end[0] + p_start[0])
                        mid_y = 0.5 * (p_end[1] + p_start[1]) + self.rng.uniform(0.2, 0.8)
                        bridge_strokes.append(
                            {
                                "page": self.page_idx,
                                "pts": [(p_end[0], p_end[1], 0.42), (mid_x, mid_y, 0.36), (p_start[0], p_start[1], 0.45)],
                                "width": 0.38,
                            }
                        )

            out_boxes.append(bs)
            cur_x = max(cur_x, bs.maxx)
            prev_last_ch = last_ch
            i += step

        if not out_boxes:
            return Box([], 0, -fs * 0.6, 0, 0)
        sts = [s for b in out_boxes for s in b.strokes] + bridge_strokes
        return Box(
            sts,
            min(b.minx for b in out_boxes),
            min(b.miny for b in out_boxes),
            max(b.maxx for b in out_boxes),
            max(b.maxy for b in out_boxes),
        )

    def tokenize_inline(self, text: str) -> list[tuple[str, str, bool]]:
        """
        Split a paragraph into [('word'|'math', val, attach_prev), ...] tokens preserving inline $...$ spans.
        When punctuation immediately follows `$...$` with NO whitespace (e.g. `$pos$:`, `$x$,`, `$f(x)$.`),
        `attach_prev=True` binds it into the same non-breaking wrapping group so punctuation NEVER orphans
        onto the start of the next line!
        """
        tokens: list[tuple[str, str, bool]] = []
        pos = 0
        for m in re.finditer(r"(?<!\\)\$(.+?)(?<!\\)\$", text):
            pre = text[pos : m.start()]
            # Check if `pre` begins with punctuation attached directly to the previous math token!
            if tokens and tokens[-1][0] == "math" and pre and not pre[0].isspace():
                m_att = re.match(r"^([^\s]+)(.*)", pre, re.S)
                if m_att:
                    tokens.append(("word", m_att.group(1), True))
                    pre = m_att.group(2)
            for w in pre.split():
                tokens.append(("word", w, False))
            tokens.append(("math", m.group(1).strip(), False))
            pos = m.end()
        tail = text[pos:]
        if tokens and tokens[-1][0] == "math" and tail and not tail[0].isspace():
            m_att = re.match(r"^([^\s]+)(.*)", tail, re.S)
            if m_att:
                tokens.append(("word", m_att.group(1), True))
                tail = m_att.group(2)
        for w in tail.split():
            tokens.append(("word", w, False))
        return tokens

    def _render_token(self, kind: str, val: str, fs: float) -> Box | None:
        """Box for a word or inline-math token; math that fails to render falls back to plain letters."""
        if kind == "word":
            return self.render_word(val, fs)
        try:
            self.tex.base_fs = fs
            return self.tex.render_latex_fragment(val, fs)
        except Exception:
            log.warning("math fragment fell back to plain letters: %r", val, exc_info=True)
            return self.render_word(val, fs)

    def _render_tokens(self, tokens: list[tuple[str, str, bool]], fs: float) -> list[_Tok]:
        rendered: list[_Tok] = []
        for kind, val, attach_prev in tokens:
            b = self._render_token(kind, val, fs)
            if b is not None and b.strokes:
                rendered.append((kind, val, b, attach_prev))
        return rendered

    def _place_line(self, l_toks: list[_Tok], start_x: float, word_gap: float) -> list[Box]:
        cur_x = start_x + self.rng.uniform(-0.8, 1.0)
        placed: list[Box] = []
        for ti, (_, _, b, _) in enumerate(l_toks):
            if ti > 0:
                cur_x += _token_gap(l_toks, ti, word_gap) + self.rng.uniform(-0.30, 0.38)
            bs = b.shifted(cur_x - b.minx, 0.0)
            placed.append(bs)
            cur_x = bs.maxx
        return placed

    def _wrist_drifted_strokes(self, placed: list[Box], start_x: float) -> list[dict[str, Any]]:
        """Apply one smooth correlated wrist-drift wave across the entire line."""
        slope = self.rng.uniform(-0.004, 0.0035)
        amp = self.rng.uniform(0.45, 0.95)
        phase = self.rng.uniform(0.0, 2.0 * math.pi)
        line_sts: list[dict[str, Any]] = []
        for pb in placed:
            for st in pb.strokes:
                if "raw_bezier" in st:
                    ox, oy, cmds = st["raw_bezier"]
                    dy = _wrist_drift(ox, start_x, slope, amp, phase)
                    line_sts.append({**st, "raw_bezier": (ox, oy + dy, cmds)})
                else:
                    pts = [(x, y + _wrist_drift(x, start_x, slope, amp, phase), w) for x, y, w in st["pts"]]
                    line_sts.append({**st, "pts": pts})
        return line_sts

    def _layout_line(self, l_toks: list[_Tok], start_x: float, word_gap: float):
        placed = self._place_line(l_toks, start_x, word_gap)
        line_sts = self._wrist_drifted_strokes(placed, start_x)
        minx = min(b.minx for b in placed)
        miny = min(b.miny for b in placed) - 1.5
        maxx = max(b.maxx for b in placed)
        maxy = max(b.maxy for b in placed) + 1.5
        return line_sts, (minx, miny, maxx, maxy)

    def layout_paragraph_lines(
        self,
        text: str,
        start_x: float,
        max_width: float,
        fs: float,
    ) -> list[tuple[list[dict[str, Any]], tuple[float, float, float, float]]]:
        """
        Wrap a mixed English + inline `$...$` math paragraph into lines at `max_width`,
        keeping attached punctuation non-breaking and applying a correlated low-frequency
        human wrist-drift wave to each line!
        Returns list of `(line_strokes_at_y0, (minx, miny, maxx, maxy))` where y=0 is each line's baseline.
        """
        # Clear 4-5:1 word-gap vs intra-word letter-gap SNR for effortless reading rhythm
        word_gap = max(5.6, fs * 0.56)
        rendered = self._render_tokens(self.tokenize_inline(text), fs)
        lines_toks = _wrap_groups(_group_nonbreaking(rendered), max_width, word_gap)
        return [self._layout_line(l_toks, start_x, word_gap) for l_toks in lines_toks]


def paginate_paper_blocks(
    blocks: list[tuple[str, str]],
    bank,
    rng: random.Random,
    page_w: float = 612.0,
    page_h: float = 792.0,
    margin_x: float = 42.0,
    margin_top: float = 54.0,
    margin_bot: float = 40.0,
    base_fs: float = 11.2,
) -> list[list[dict[str, Any]]]:
    """
    Paginate a list of structured paper blocks:
      - ('title', text)
      - ('h1', text) / ('h2', text)
      - ('p', text_with_inline_$math$)
      - ('eq', display_latex)
    Returns `pages_strokes[page_idx] = list of strokes in page coordinates`.
    """
    max_w = page_w - 2.0 * margin_x
    pages: list[list[dict[str, Any]]] = [[]]
    cur_y = margin_top
    eng = ProseHandwritingEngine(bank, rng=rng, page_idx=0, base_fs=base_fs)

    def _new_page():
        nonlocal cur_y
        pages.append([])
        cur_y = margin_top
        eng.page_idx = len(pages) - 1
        eng.tex.page_idx = len(pages) - 1

    for bkind, content in blocks:
        if bkind in ("title", "h1", "h2"):
            fs = base_fs * (1.35 if bkind == "title" else (1.18 if bkind == "h1" else 1.08))
            if cur_y > margin_top + 10.0:
                cur_y += 10.0 if bkind == "h2" else 14.0
            lines = eng.layout_paragraph_lines(content, margin_x, max_w, fs)
            for l_sts, bb in lines:
                lh = max(fs * 1.4, bb[3] - bb[1])
                if cur_y + lh > page_h - margin_bot:
                    _new_page()
                base_y = cur_y + max(fs * 0.9, -bb[1])
                for st in l_sts:
                    pages[-1].append(shift_stroke_xy(st, 0.0, base_y))
                if bkind in ("title", "h1"):
                    uy = base_y + max(3.0, bb[3] + 2.5)
                    u_pts = [(px, py, pw * 1.24) for px, py, pw in synthesize_hand_rule(bb[0], uy, bb[2], uy, rng)]
                    pages[-1].append({"page": len(pages) - 1, "pts": u_pts, "width": 0.56})
                cur_y = base_y + max(fs * 0.45, bb[3]) + (8.0 if bkind == "title" else 5.5)
            cur_y += 4.0

        elif bkind == "p":
            lines = eng.layout_paragraph_lines(content, margin_x, max_w, base_fs)
            for l_sts, bb in lines:
                above = max(base_fs * 0.92, -bb[1])
                below = max(base_fs * 0.42, bb[3])
                if cur_y + above + below > page_h - margin_bot:
                    _new_page()
                base_y = cur_y + above
                for st in l_sts:
                    pages[-1].append(shift_stroke_xy(st, 0.0, base_y))
                cur_y = base_y + below + 6.2
            cur_y += 6.5

        elif bkind == "eq":
            cur_y += 4.0
            sts, bb, eq_h = layout_latex_line_texbox(
                latex=content,
                start_x=margin_x + 10.0,
                baseline_y=0.0,
                bank=bank,
                rng=rng,
                fontsize=base_fs * 1.06,
                max_width=max_w - 20.0,
                box_final=False,
                page_idx=len(pages) - 1,
            )
            if cur_y + eq_h + 8.0 > page_h - margin_bot:
                _new_page()
            # Center display equation horizontally!
            eq_w = max(1.0, bb[2] - bb[0])
            dx = (margin_x + 0.5 * (max_w - eq_w)) - bb[0]
            dy = (cur_y + 4.0) - bb[1]
            for st in sts:
                pages[-1].append(shift_stroke_xy(st, dx, dy))
            cur_y = cur_y + 4.0 + eq_h + 12.0

    return pages
