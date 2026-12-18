"""Process-global engine knobs: tunable constants that experiments / `nbw score --knobs` override.

Defaults = the shipped engine (tests/test_golden.py pins its output). Shipped 2026-12 (naturalness round 2): the
fidelity-gated config of the round-1/2 research (E4 size-matched variants with the user's own variance, E5 letter
proportions + descender stretch, F3 math geometry); opt AUC 0.9489 -> 0.9159, audit 0.9255 -> 0.8814, `nbw
fidelity` PASS. The pre-ship engine stays reachable: `LEGACY` holds its values for every changed field
(`nbw score --knobs '<LEGACY as JSON>'`; tests/test_golden.py pins it too). Research knobs that did not pass the
fidelity gate (hooks, bank bars, wild glyphs, jitter, prose gaps, F1/F2) default off. Engine code reads `current()`
at call time, never caches it.

Sources, in increasing precedence:
  1. defaults (the dataclass)
  2. env NBW_KNOBS='{"damp_gain": 0.5}' (read once at import; inherited by worker processes)
  3. `set_knobs(...)` / `with use(...)` (e.g. `nbw score --knobs '<json>'`)
Unknown keys are an error (a typo must not silently evaluate the baseline).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

ENV = "NBW_KNOBS"
SIZE_MATCH_MODES = ("off", "units", "uniform")


@dataclass(frozen=True)
class Knobs:
    # route1_bank: intra-symbol variant height variation kept around the symbol median
    # (scale = 1 + damp_gain * (variant_h / median_h - 1), clipped to 1 +- damp_clip)
    damp_gain: float = 1.0
    damp_clip: float = 0.15
    # route1_bank pick_size_matched variant preference. "off": legacy (page-pt target height vs card-unit variant
    # height, so in practice always the 6 smallest variants); "units": target converted to card units
    # (target_h / sc_global); "uniform": no size preference (any variant outside the LRU window).
    size_match_fix: str = "uniform"
    # variant_filter (card + wild glyph pools): "on" never draws a variant that the three readers of
    # variant_filter.py (offline OCR in context, a font-trained reader, a reader of the user's own hand) read as
    # another symbol, relative to that symbol's own variants; "off" = every variant (legacy). vf_tau: a reading B
    # counts if log P(B) > log P(A) - vf_tau; vf_delta: ... and is > vf_delta nats more B-like than A's variants
    # typically are; vf_ocr_ratio: OCR read rate at most this share of the symbol's best 3 (and <= 1/2); vf_min_keep:
    # variants a symbol always keeps (its least flagged ones).
    variant_filter: str = "on"
    vf_tau: float = 1.0
    vf_delta: float = 3.5
    vf_ocr_ratio: float = 0.5
    vf_min_keep: int = 3
    # route1_bank per-glyph rigid jitter, iid per bank glyph, truncated at jit_trunc SDs (0 = off):
    # log-scale SD, rotation SD (rad, about the glyph anchor), vertical offset SD (em = font size).
    # Horizontal offsets are not jittered here: tex_box_engine re-anchors every glyph box at its ink minx.
    jit_ls: float = 0.0
    jit_rot: float = 0.0
    jit_dy: float = 0.0
    jit_trunc: float = 2.5
    jit_twins: float = 1.0  # jitter multiplier for size-twin glyphs (route1_bank.SIZE_TWINS: o/O/0, x/X, comma ...)

    # route1_bank + wild_bank (E3): probability that a glyph is drawn from the wild in-context bank (the user's own
    # fast in-line glyphs harvested from harvest-split notes) instead of the card; 0 = card only (shipped behaviour).
    p_wild: float = 0.0
    wild_min: int = 20  # a symbol uses the wild bank only with at least this many accepted wild variants
    wild_top: int = 0  # > 0: only the wild_top symbols with the most wild variants (0 = every eligible symbol)
    wild_card: str = "wild_card.json"  # wild card file (relative to data/penmark_card, or absolute)
    # where wild glyphs may be drawn: "all" | "base" = not in scripts or fraction numerators / denominators (any glyph
    # at script font size, \cfrac / \binom parts) nor in accent bases (\vec B, \hat x): a fast in-line glyph shrunk
    # or stacked there reads as another symbol / a script
    wild_ctx: str = "all"

    # E2 hand-drawn horizontal bars (hbar_bank): "off" | "bank" (harvested real bar residuals)
    hbar_mode: str = "off"
    # residual blend: 0 = straight chord, 1 = the harvested stroke as written
    hbar_amp: float = 1.0
    # where bank bars apply: "all" | "rules" (fraction bar, radical overbar, overline, arrow shafts) | "glyphs" (card = - + ...)
    hbar_scope: str = "all"
    # > 0: bank-drawn \vec shafts stay within this many pt of their chord (a 2pt bow on a 7pt shaft reads as ~)
    vec_dev_pt: float = 0.0

    # route1_bank._letter_scale (E5 vertical proportions): letter height ratio (to the x-height) =
    # (1 - letter_spring) * clip(card ratio, letter_clamp * ideal) + letter_spring * ideal, then the scale is kept
    # within letter_band (single glyphs) / lig_band (ligatures) times the card's global scale.
    letter_spring: float = 0.0
    letter_clamp: tuple[float, float] = (0.5, 1.6)
    letter_band: tuple[float, float] = (0.5, 1.6)
    lig_band: tuple[float, float] = (0.86, 1.14)
    # ideal ratios: "" = symbols.IDEAL_HEIGHT_RATIO; else a glyph_ratios table (per-symbol, then per-class medians)
    ratio_table: str = ""
    # stretch of the ink below the baseline for glyphs that dip under it (descenders); 1 = card shape
    desc_stretch: float = 1.5
    # engine x-height as a fraction of the font size
    xh_frac: float = 0.56
    # deslant (E5): add deslant * max(0, tan(symbol's median card lean) - tan(slant_target_deg)) to the glyph shear
    deslant: float = 0.0
    slant_target_deg: float = 5.0
    # tex_box_engine horizontal spacing (E7)
    # \text letters: with probability prose_gap_p, keep >= prose_gap_xh * x-height (* lognormal(prose_gap_sigma))
    # of clear ink between consecutive glyphs; 0 = optical kerning only
    prose_gap_xh: float = 0.0
    prose_gap_p: float = 1.0
    prose_gap_sigma: float = 0.0
    # "bbox": the sampled min gap is measured between glyph bounding boxes (E7); "contour": it is added to the optical
    # (silhouette) kerning gap instead, so a letter can still tuck under an overhang (F, T, W) without a false word gap
    prose_gap_mode: str = "bbox"
    prose_gap_cap_xh: float = 0.0  # > 0: cap on the sampled min gap (x-height units); clips the lognormal tail
    word_gap_scale: float = 1.0  # \text inter-word gap
    # F2 prose (\text runs) fidelity: multipliers on p_wild and on the per-glyph rigid jitter (jit_*) inside \text
    # (the wild bank holds math-context glyphs; per-glyph iid jitter breaks words apart), an extra uniform deslant of
    # \text glyphs (degrees, + = more upright), and where desc_stretch applies: "all" glyphs whose card ink dips under
    # the baseline anchor, or "desc" = only glyphs containing a descender letter (not dipping ligatures like es/is/st)
    text_wild: float = 1.0
    text_jit: float = 1.0
    text_deslant_deg: float = 0.0
    # \text letters: extra spring of the height ratio toward the ideal (text_ratio_table if set, else the letter ideal)
    text_spring: float = 0.0
    # probability that a \text letter group with a card ligature (at, in, es, the, ing ...) is written as that
    # connected ligature; otherwise its letters are written one by one (1 = always, shipped behaviour)
    text_lig: float = 1.0
    text_ratio_table: str = ""
    desc_scope: str = "all"
    op_gap_scale: float = 1.0  # math gap around = + - etc. (WIDE_OPS / MED_OPS)
    gap_jitter: float = 1.0  # half-width scale of the math hlist gap jitter

    # stroke_hooks: fitted pen-landing hooks / end flicks (probability multipliers on the fitted per-cell deficit;
    # 0 = off) and a size multiplier on the real hook shapes
    hooks_scale: float = 0.0
    flicks_scale: float = 0.0
    hooks_size: float = 1.0
    text_flat_hooks: float = 1.0  # multiplier on both probabilities for flat strokes inside \text runs
    # multiplier on both probabilities inside scripts and fraction numerators / denominators (a flick on a small
    # fraction digit reads as a subscript: 2 -> 2_1); 0 = none there
    hook_small: float = 1.0
    hook_brackets: bool = True  # False: no hooks / flicks on ( ) [ ] { } (a curled ')' reads as J)
    # F1 math-rule fidelity (a hook must never turn a bar into an arrow, '<-' or '≈'):
    # hook_rules=False: no fitted hooks on synthetic rules (fraction / overline / radical bars, arrow shafts) nor
    # on \vec arrows; hook_flat=False: none on any flat stroke either (= - + bars, the bars of E F T L)
    hook_rules: bool = True
    hook_flat: bool = True
    # hbar_bank end hooks: "stretch" (hooks scale with the bar: a 1pt pen-landing curl on a 6pt real bar becomes
    # a 5pt barb on a 30pt fraction bar) | "abs" (only the bar core is stretched; the landing hook / lift-off flick
    # keep their real absolute size times hbar_hook_scale on glyph bars (= - +) and hbar_rule_hooks on rules
    # (fraction / radical / overline bars, \vec shafts); each end's reach capped at hbar_hook_pt engine pt if > 0).
    hbar_hooks: str = "stretch"
    hbar_hook_scale: float = 1.0
    hbar_hook_pt: float = 0.0
    hbar_rule_hooks: float = 1.0
    # multi-bar glyphs (= ≡ ⇒): max off-chord deviation of each bar's core as a fraction of the gap between the
    # bars (0 = off). Two bars bowing / waving the same way read as ≈ (hooks: see hbar_hook_pt)
    hbar_multi_dev: float = 0.0
    # = - + ± ≡: also redraw hooked / bowed bars (route1_bank._hand_drawn_bars), not only near-straight ones
    hbar_loose: bool = False
    # layout_apply: an accent (\vec, \hat, \bar, ...) follows its base glyph's size residual (keeps its clearance
    # above the rescaled base); off = the base grows into a fixed accent (a \vec arrow cutting through B / E)
    accent_follow: bool = False

    # F3 math geometry (LEGACY = the old TeX-like layout). Calibrated against the user's real glyph boxes
    # (data/layout_fit fits, harvest notes): real fraction bars span about the content width, not content + 2x3.5pt.
    # tex_box_engine fraction bar: width = max(widest of num/den, frac_min_w) + 2 * frac_pad (pt), times
    # lognormal(frac_w_sd) (never below FRAC_MIN_COVER of the content); num/den clearances (4.0 / 4.6pt) * frac_gap
    frac_pad: float = 0.0
    frac_min_w: float = 6.0
    frac_w_sd: float = 0.12
    frac_gap: float = 0.85
    # tex_box_engine: first-level sub/superscript boxes scaled by this about their anchor (sub top, sup bottom)
    script_scale: float = 0.86
    # math axis height (fraction of the font size) for centred glyphs (= + - brackets, big operators, fraction bars)
    math_axis: float = 0.27
    # route1_bank glyph heights: brackets (1.12 fs), big operators (1.42 / 1.78 fs), '+' / '±' (0.58 fs)
    bracket_h: float = 0.8
    tall_op_h: float = 0.72
    plus_h: float = 0.85

    def __post_init__(self) -> None:
        if self.size_match_fix not in SIZE_MATCH_MODES:
            raise ValueError(f"knob size_match_fix: expected one of {SIZE_MATCH_MODES}, got {self.size_match_fix!r}")
        if self.variant_filter not in ("off", "on"):
            raise ValueError(f"knob variant_filter must be 'off' or 'on', got {self.variant_filter!r}")
        if self.vf_min_keep < 1 or self.vf_tau < 0.0 or self.vf_delta < 0.0 or not 0.0 <= self.vf_ocr_ratio <= 1.0:
            raise ValueError("knobs vf_min_keep >= 1, vf_tau / vf_delta >= 0, vf_ocr_ratio in [0, 1]")
        if self.jit_trunc <= 0.0:
            raise ValueError(f"knob jit_trunc must be > 0, got {self.jit_trunc!r}")
        if self.hbar_mode not in ("off", "bank"):
            raise ValueError(f"knob hbar_mode must be 'off' or 'bank', got {self.hbar_mode!r}")
        if self.prose_gap_mode not in ("bbox", "contour"):
            raise ValueError(f"knob prose_gap_mode must be 'bbox' or 'contour', got {self.prose_gap_mode!r}")
        if self.desc_scope not in ("all", "desc"):
            raise ValueError(f"knob desc_scope must be 'all' or 'desc', got {self.desc_scope!r}")
        if self.hbar_scope not in ("all", "rules", "glyphs"):
            raise ValueError(f"knob hbar_scope must be 'all', 'rules' or 'glyphs', got {self.hbar_scope!r}")
        for name in ("script_scale", "bracket_h", "tall_op_h", "plus_h", "frac_gap"):
            if not 0.3 <= getattr(self, name) <= 2.0:
                raise ValueError(f"knob {name} must be in [0.3, 2.0], got {getattr(self, name)!r}")
        if self.frac_w_sd < 0.0 or self.frac_min_w < 0.0:
            raise ValueError("knobs frac_w_sd and frac_min_w must be >= 0")
        if self.wild_ctx not in ("all", "base"):
            raise ValueError(f"knob wild_ctx must be 'all' or 'base', got {self.wild_ctx!r}")
        if self.vec_dev_pt < 0.0 or self.hook_small < 0.0:
            raise ValueError("knobs vec_dev_pt and hook_small must be >= 0")
        if self.hbar_hooks not in ("stretch", "abs"):
            raise ValueError(f"knob hbar_hooks must be 'stretch' or 'abs', got {self.hbar_hooks!r}")

    def hbar(self, scope: str) -> bool:
        """Bank bars are on for `scope` ("rules" or "glyphs")."""
        return self.hbar_mode == "bank" and self.hbar_scope in ("all", scope)


DEFAULT = Knobs()

# The pre-ship engine (before 2026-12): its value for every field whose default changed when the research config
# shipped. `use(LEGACY)` / `nbw score --knobs '<json.dumps(LEGACY)>'` writes exactly as the old engine did.
LEGACY: dict[str, Any] = {
    "damp_gain": 0.25,
    "damp_clip": 0.05,
    "size_match_fix": "off",
    "variant_filter": "off",
    "letter_spring": 0.48,
    "letter_clamp": (0.78, 1.28),
    "letter_band": (0.76, 1.24),
    "desc_stretch": 1.0,
    "frac_pad": 3.5,
    "frac_min_w": 12.0,
    "frac_w_sd": 0.0,
    "frac_gap": 1.0,
    "script_scale": 1.0,
    "math_axis": 0.34,
    "bracket_h": 1.0,
    "tall_op_h": 1.0,
    "plus_h": 1.0,
}


def from_mapping(d: Mapping[str, Any] | None, base: Knobs = DEFAULT) -> Knobs:
    d = dict(d or {})
    known = {f.name: f for f in fields(Knobs)}
    bad = sorted(set(d) - set(known))
    if bad:
        raise ValueError(f"unknown engine knob(s) {bad}; known: {sorted(known)}")
    return replace(base, **{k: _coerce(k, getattr(base, k), v) for k, v in d.items()})


def _coerce(name: str, cur: Any, v: Any) -> Any:
    """JSON -> field type: lists become tuples, ints become floats; anything else must already match."""
    if isinstance(cur, tuple) and isinstance(v, list | tuple):
        return tuple(v)
    if isinstance(cur, float) and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if not isinstance(v, type(cur)) or (isinstance(v, bool) != isinstance(cur, bool)):
        raise ValueError(f"knob {name}: expected {type(cur).__name__}, got {v!r}")
    return v


def from_json(s: str | None, base: Knobs = DEFAULT) -> Knobs:
    if not s or not s.strip():
        return base
    d = json.loads(s)
    if not isinstance(d, dict):
        raise ValueError(f"{ENV} / --knobs must be a JSON object, got {type(d).__name__}")
    return from_mapping(d, base)


_current: Knobs = from_json(os.environ.get(ENV))


def current() -> Knobs:
    return _current


def set_knobs(k: Knobs | Mapping[str, Any] | None) -> Knobs:
    """Replace the process-global knobs (a mapping is applied on top of the defaults); returns the previous ones."""
    global _current
    prev = _current
    _current = k if isinstance(k, Knobs) else from_mapping(k)
    return prev


@contextmanager
def use(k: Knobs | Mapping[str, Any] | None) -> Iterator[Knobs]:
    prev = set_knobs(k)
    try:
        yield _current
    finally:
        set_knobs(prev)


def overrides(k: Knobs | None = None) -> dict[str, Any]:
    """Only the fields that differ from the defaults (what to log next to a score)."""
    k = k or _current
    return {n: v for n, v in asdict(k).items() if v != getattr(DEFAULT, n)}
