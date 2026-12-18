"""E5/E7 knobs (vertical proportions, deslant, descender stretch, spacing): exact geometry helpers + knob effects."""

import json
import math
import random
from pathlib import Path

import pytest

from notability_ai.handwriting import engine_knobs, glyph_ratios
from notability_ai.handwriting.route1_bank import _ideal_ratio, _variant_lean, transform_raw_bezier_stroke
from notability_ai.handwriting.symbols import IDEAL_HEIGHT_RATIO

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "data" / "penmark_card" / "personal_card.json"


def _line(x0, y0, x1, y1):
    return {"ox": x0, "oy": y0, "segs": [["M", 0.0, 0.0, 1.0], ["L", x1 - x0, y1 - y0, 1.0]]}


def test_variant_lean_sign_and_none():
    # y grows downward: a stem whose top (small y) is right of its bottom leans right (+)
    assert _variant_lean({"strokes": [_line(0, 10, 2, 0)]}) == pytest.approx(0.2, abs=1e-6)
    assert _variant_lean({"strokes": [_line(2, 10, 0, 0)]}) == pytest.approx(-0.2, abs=1e-6)
    assert _variant_lean({"strokes": [_line(0, 0, 10, 0)]}) is None  # no near-vertical ink


def test_below_stretch_only_moves_points_under_the_anchor():
    st = {"ox": 0.0, "oy": -4.0, "segs": [["M", 0.0, 0.0, 1.0], ["L", 0.0, 10.0, 1.0]]}  # y from -4 to 6
    _, bb1 = transform_raw_bezier_stroke(st, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    _, bb2 = transform_raw_bezier_stroke(st, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, below_stretch=1.5)
    assert bb1[1] == pytest.approx(-4.0) and bb2[1] == pytest.approx(-4.0)
    assert bb1[3] == pytest.approx(6.0) and bb2[3] == pytest.approx(9.0)


def test_ideal_ratio_table_overrides(tmp_path):
    t = tmp_path / "r.json"
    t.write_text(json.dumps({"symbol": {"a": 0.9}, "class": {"ascender": 1.7, "x_height": 1.0}}))
    glyph_ratios.load.cache_clear()
    assert _ideal_ratio("a", "x_height", "") == IDEAL_HEIGHT_RATIO["x_height"]
    assert _ideal_ratio("f", "ascender", "") == 1.66  # built-in special case
    assert _ideal_ratio("a", "x_height", str(t)) == 0.9
    assert _ideal_ratio("l", "ascender", str(t)) == 1.7
    assert _ideal_ratio("f", "ascender", str(t)) == 1.66  # specials win over the class fallback
    assert _ideal_ratio("y", "descender", str(t)) == IDEAL_HEIGHT_RATIO["descender"]  # class missing from table
    t.write_text(json.dumps({"symbol": {"1": 1.1, "0": 0.9}, "class": {"digit": 1.1}}))
    glyph_ratios.load.cache_clear()
    assert _ideal_ratio("1", "digit", str(t)) == 1.44  # numerals never take table ratios (1 vs l, 0 vs o)
    assert _ideal_ratio("0", "digit", str(t)) == IDEAL_HEIGHT_RATIO["digit"]


@pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")
@pytest.mark.parametrize(
    "latex,knobs",
    [
        (r"\text{pygmy quickly}", {"desc_stretch": 1.0}),
        (r"\text{the hill}", {"deslant": 1.0, "slant_target_deg": 0.0}),
        (r"\text{a little word}", {"prose_gap_xh": 0.4}),
        (r"\text{two words}", {"word_gap_scale": 2.0}),
        (r"x+y=z", {"op_gap_scale": 0.5}),
        (r"\text{balloon}", {"letter_spring": 0.48, "letter_clamp": [0.78, 1.28], "letter_band": [0.76, 1.24]}),
    ],
)
def test_knobs_change_output_and_defaults_do_not(latex, knobs):
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    def render(kn):
        bank = LosslessPersonalBank(str(CARD), seed=3)
        with engine_knobs.use(kn):
            sts, _, _ = layout_latex_line_texbox(latex, 0.0, 0.0, bank, random.Random(5), fontsize=13.0, max_width=1e9)
        return json.dumps([s.get("raw_bezier", s.get("points")) for s in sts], default=str)

    base = render({})
    assert render({k: getattr(engine_knobs.DEFAULT, k) for k in knobs}) == base
    assert render(knobs) != base


def test_prose_min_gap_off_draws_no_rng():
    from notability_ai.handwriting.tex_box_engine import TeXBoxRenderer

    r = TeXBoxRenderer.__new__(TeXBoxRenderer)
    r.rng = random.Random(0)
    state = r.rng.getstate()
    assert r._prose_min_gap(engine_knobs.DEFAULT, 13.0) == -math.inf
    assert r.rng.getstate() == state
    k = engine_knobs.from_mapping({"prose_gap_xh": 0.5})
    assert r._prose_min_gap(k, 10.0) == pytest.approx(0.5 * 10.0 * k.xh_frac)
