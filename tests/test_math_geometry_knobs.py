"""F3 math-geometry knobs (fraction bar fit, script scale, math axis, bracket / big-operator / plus heights)."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from notability_ai.handwriting import engine_knobs
from notability_ai.handwriting.strokes import scale_stroke_xy, stroke_pts
from notability_ai.handwriting.tex_box_engine import FRAC_MIN_COVER, Box, TeXBoxRenderer

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "data" / "penmark_card" / "personal_card.json"
needs_card = pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")


def test_scale_stroke_is_exact_about_anchor():
    bz = {"raw_bezier": (10.0, 4.0, [("M", 0.0, 0.0, 1.0), ("C", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.8)])}
    s = scale_stroke_xy(bz, 0.5, 10.0, 0.0)
    assert s["raw_bezier"] == (10.0, 2.0, [("M", 0.0, 0.0, 1.0), ("C", 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.8)])
    pl = scale_stroke_xy({"pts": [(2.0, 2.0, 1.1), (4.0, 0.0, 0.9)]}, 2.0, 2.0, 0.0)
    assert pl["pts"] == [(2.0, 4.0, 1.1), (6.0, 0.0, 0.9)]
    b = Box([pl], 0.0, -2.0, 4.0, 2.0, sym="x", is_block=True).scaled(0.5, 0.0, -2.0)
    assert (b.minx, b.miny, b.maxx, b.maxy, b.sym, b.is_block) == (0.0, -2.0, 2.0, 0.0, "x", True)


@pytest.mark.parametrize("bad", [{"script_scale": 0.1}, {"bracket_h": 3.0}, {"frac_w_sd": -0.1}, {"frac_min_w": -1.0}])
def test_knob_validation(bad):
    with pytest.raises(ValueError):
        engine_knobs.from_mapping(bad)


def _frac_renderer():
    r = TeXBoxRenderer.__new__(TeXBoxRenderer)
    r.rng, r.base_fs, r.page_idx = random.Random(0), 13.0, 0
    return r


def test_frac_stack_legacy_is_tex_and_fit_tracks_content():
    r = _frac_renderer()
    num, den = Box([], 0.0, -6.0, 4.0, 0.0), Box([], 0.0, -6.0, 20.0, 0.0)
    state = r.rng.getstate()
    with engine_knobs.use(engine_knobs.LEGACY):
        _, _, w = r._frac_stack(num, den, -4.4)
        assert w == 20.0 + 7.0 and r.rng.getstate() == state  # TeX-like: no rng draw
        _, _, w = r._frac_stack(Box([], 0.0, -6.0, 3.0, 0.0), num, -4.4)
        assert w == 12.0 + 7.0  # minimum width
    with engine_knobs.use({"frac_pad": 0.0, "frac_min_w": 0.0, "frac_w_sd": 0.0, "frac_gap": 0.5}):
        n_s, d_s, w = r._frac_stack(num, den, -4.4)
        assert w == 20.0
        assert n_s.maxy == pytest.approx(-4.4 - 2.0) and d_s.miny == pytest.approx(-4.4 + 2.3)
    with engine_knobs.use({"frac_pad": -5.0, "frac_min_w": 0.0, "frac_w_sd": 0.3}):
        ws = [r._frac_stack(num, den, -4.4)[2] for _ in range(200)]
    assert min(ws) >= FRAC_MIN_COVER * 20.0 - 1e-9


def _render(latex, kn):
    from notability_ai.handwriting.layout_fit import engine_units
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    bank = LosslessPersonalBank(str(CARD), seed=3)
    with engine_knobs.use(kn):
        sts, _, _ = layout_latex_line_texbox(latex, 0.0, 0.0, bank, random.Random(5), fontsize=13.0, max_width=1e9)
    return sts, engine_units(sts)


@needs_card
@pytest.mark.parametrize(
    "latex,knobs",
    [
        (r"\frac{1}{2}=x", {"frac_pad": 3.5, "frac_min_w": 12.0}),
        (r"x_1+y^2", {"script_scale": 0.85}),
        (r"a=b-c", {"math_axis": 0.34}),
        (r"(a+b)", {"bracket_h": 1.0, "plus_h": 1.0}),
        (r"\int f\,dx", {"tall_op_h": 0.7}),
    ],
)
def test_knobs_change_output_and_defaults_do_not(latex, knobs):
    def dump(kn):
        return json.dumps([s.get("raw_bezier", s.get("pts")) for s in _render(latex, kn)[0]], default=str)

    base = dump({})
    assert dump({k: getattr(engine_knobs.DEFAULT, k) for k in knobs}) == base
    assert dump(knobs) != base


def _unit(units, sym, lvl=""):
    return next(u[2] for u in units if u[0] == sym and u[3] == lvl)


@needs_card
def test_script_scale_shrinks_subscript_and_keeps_its_top():
    _, u0 = _render(r"x_2", {**engine_knobs.LEGACY, "script_scale": 1.0})
    _, u1 = _render(r"x_2", {**engine_knobs.LEGACY, "script_scale": 0.8})
    a, b = _unit(u0, "2", "_"), _unit(u1, "2", "_")
    assert np.ptp(b[:, 1]) == pytest.approx(0.8 * np.ptp(a[:, 1]), rel=0.03)
    assert b[:, 1].min() == pytest.approx(a[:, 1].min(), abs=0.05)


@needs_card
def test_math_axis_moves_operators_and_fraction_bar():
    def centre_and_bar(kn):
        sts, units = _render(r"a=\frac{1}{2}", kn)
        eq = _unit(units, "=")
        bar = next(stroke_pts(s) for s in sts if "gid" not in s and np.ptp(stroke_pts(s)[:, 0]) > 4.0)
        return 0.5 * (eq[:, 1].min() + eq[:, 1].max()), float(np.median(bar[:, 1]))

    (c0, b0), (c1, b1) = centre_and_bar({"math_axis": 0.34}), centre_and_bar({"math_axis": 0.24})
    assert c1 - c0 == pytest.approx(0.10 * 13.0, abs=0.6)  # y down: a lower axis = larger y
    assert b1 - b0 == pytest.approx(0.10 * 13.0, abs=0.6)
