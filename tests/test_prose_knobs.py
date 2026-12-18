"""F2 prose (\\text) knobs: scoped to \\text runs, default-neutral, and the gap cap / contour mode."""

import json
import math
import random
from pathlib import Path

import pytest

from notability_ai.handwriting import engine_knobs

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "data" / "penmark_card" / "personal_card.json"
needs_card = pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")

C1 = {
    "hooks_scale": 1.5,
    "flicks_scale": 1.5,
    "jit_ls": 0.145,
    "jit_rot": 0.073,
    "jit_dy": 0.075,
    "desc_stretch": 1.5,
    "letter_spring": 0.0,
    "prose_gap_xh": 0.3,
    "prose_gap_sigma": 0.5,
}


def _render(latex: str, kn: dict) -> str:
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    bank = LosslessPersonalBank(str(CARD), seed=3)
    with engine_knobs.use(kn):
        sts, _, _ = layout_latex_line_texbox(latex, 0.0, 0.0, bank, random.Random(5), fontsize=13.0, max_width=1e9)
    assert bank.text_run is False  # restored after every \text run
    return json.dumps([s.get("raw_bezier", s.get("points")) for s in sts], default=str)


@needs_card
@pytest.mark.parametrize(
    "knobs",
    [
        {"text_jit": 0.3},
        {"text_deslant_deg": 4.0},
        {"text_spring": 0.6},
        {"desc_scope": "desc"},
        {"prose_gap_mode": "contour"},
        {"prose_gap_cap_xh": 0.2},
        {"text_lig": 0.0},
        {"jit_twins": 0.0},
    ],
)
def test_prose_knobs_change_text_and_defaults_do_not(knobs):
    latex = r"\text{satisfies the integral}"
    base = _render(latex, C1)
    assert _render(latex, {**C1, **{k: getattr(engine_knobs.DEFAULT, k) for k in knobs}}) == base
    assert _render(latex, {**C1, **knobs}) != base


@needs_card
@pytest.mark.parametrize(
    "knobs", [{"text_jit": 0.3}, {"text_deslant_deg": 4.0}, {"text_spring": 0.6}, {"text_wild": 0.0}, {"text_lig": 0.0}, {"text_flat_hooks": 0.0}]
)
def test_text_scoped_knobs_leave_math_alone(knobs):
    latex = r"x+y=\frac{a}{b}"
    base = {**C1, "p_wild": 1.0}
    assert _render(latex, {**base, **knobs}) == _render(latex, base)


@needs_card
def test_desc_scope_keeps_real_descenders_stretched():
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank

    bank = LosslessPersonalBank(str(CARD), seed=3)
    dips = {k for k, s in bank._sym_stats.items() if s["cons_dip"] > 0.05}
    assert {"es", "is", "st"} & dips  # dipping non-descender ligatures exist on the card ...
    for latex in (r"\text{gypsy}",):  # ... while real descenders still take desc_stretch under desc_scope="desc"
        assert _render(latex, {**C1, "desc_scope": "desc"}) == _render(latex, C1)


def test_prose_gap_cap_clips_the_lognormal_tail():
    from notability_ai.handwriting.tex_box_engine import TeXBoxRenderer

    r = TeXBoxRenderer.__new__(TeXBoxRenderer)
    r.rng = random.Random(0)
    k = engine_knobs.from_mapping({"prose_gap_xh": 0.3, "prose_gap_sigma": 1.0, "prose_gap_cap_xh": 0.5})
    xh = 13.0 * k.xh_frac
    gaps = [r._prose_min_gap(k, 13.0) for _ in range(400)]
    assert max(gaps) == pytest.approx(0.5 * xh)
    assert min(gaps) < 0.3 * xh


def test_new_knob_validation():
    with pytest.raises(ValueError):
        engine_knobs.from_mapping({"prose_gap_mode": "box"})
    with pytest.raises(ValueError):
        engine_knobs.from_mapping({"desc_scope": "none"})
    assert math.isclose(engine_knobs.DEFAULT.text_jit, 1.0)
