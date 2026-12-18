"""layout_apply geometry: script siblings must not push each other (review finding), tail moves once per cluster."""

import random

import pytest

from notability_ai.handwriting.layout_apply import Line, apply
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox
from notability_ai.paths import CARD


class StubBank:
    """Only script_dx has a residual (+1 x-height); everything else None."""

    def __init__(self, xe_per_fs=0.55):
        self.data = {"_meta": {"flat": [], "xe_per_fs": xe_per_fs}}

    def estimate(self, q, ctx):
        return (1.0, "*") if q == "script_dx_res" else (None, "none")


def _render(tex):
    if not CARD.exists():
        pytest.skip(f"personal card missing: {CARD}")
    bank = LosslessPersonalBank(str(CARD), seed=0)
    sts, _, _ = layout_latex_line_texbox(tex, 0.0, 0.0, bank, random.Random(3), fontsize=13.0, max_width=1e9)
    return sts


def test_sub_sup_siblings_move_once():
    sts = _render("x_i^2 y")
    before = Line(sts).units
    rep = {}
    after = Line(apply(sts, StubBank(), 13.0, report=rep)).units
    xe = rep["xe"]
    left = lambda units, sym: next(u["eng_box"][0] for u in units if u["sym"] == sym)
    for sym in ("i", "2", "y"):
        moved = (left(after, sym) - left(before, sym)) / xe
        assert abs(moved - 1.0) < 0.02, (sym, moved)  # each script +1, tail +1 (not +2)
    assert abs(left(after, "x") - left(before, "x")) < 1e-6


class GapBank(StubBank):
    """Only in-word gaps (+1 x-height) and a join rate; optional sample spread."""

    def __init__(self, join=None, sample=None, variability=0.0):
        super().__init__()
        self.join, self.smp, self.variability = join, sample, variability

    def estimate(self, q, ctx):
        if q == "gap_res" and ctx[-1].endswith("|T"):
            return 1.0, "*"
        if q == "join" and self.join is not None:
            return self.join, "*"
        return None, "none"

    def sample(self, q, ctx, rng):
        return self.smp


def _word_shift(bank):
    sts = _render(r"\text{ab}")
    rep = {}
    before, after = Line(sts).units, Line(apply(sts, bank, 13.0, report=rep, rng=random.Random(0))).units
    return (after[-1]["eng_box"][0] - before[-1]["eng_box"][0]) / rep["xe"]


def test_join_rate_scales_word_gaps():
    assert abs(_word_shift(GapBank()) - 1.0) < 0.02
    assert abs(_word_shift(GapBank(join=0.25)) - 0.75) < 0.02  # the user joins 1 in 4 such pairs


def test_variability_mixes_in_samples():
    assert abs(_word_shift(GapBank(sample=3.0, variability=0.5)) - 2.0) < 0.02  # 1 + 0.5 * (3 - 1)
    assert abs(_word_shift(GapBank(sample=3.0, variability=0.0)) - 1.0) < 0.02


class SizeBank(StubBank):
    """Only base-glyph size residuals: every glyph grows by exp(0.3)."""

    def estimate(self, q, ctx):
        return (0.3, "*") if q == "size_res" else (None, "none")


def _centre(box):
    return 0.5 * (box[0] + box[2])


def test_accent_follows_its_rescaled_base():
    from notability_ai.handwriting import engine_knobs

    before = Line(sts := _render(r"\vec B = 0")).units
    acc = next(i for i, u in enumerate(before) if u["sym"] == "⃗")
    clearance = before[acc - 1]["eng_box"][1] - before[acc]["eng_box"][3]
    offset = _centre(before[acc]["eng_box"]) - _centre(before[acc - 1]["eng_box"])
    for follow in (False, True):
        with engine_knobs.use({"accent_follow": follow}):
            after = Line(apply(sts, SizeBank(), 13.0)).units
        b, a = after[acc - 1]["eng_box"], after[acc]["eng_box"]
        if follow:  # same clearance above the grown base, same offset from its centre
            assert b[1] - a[3] == pytest.approx(clearance, abs=0.15)  # (re-sampled ink)
            assert _centre(a) - _centre(b) == pytest.approx(offset, abs=0.15)
        else:  # legacy: the base grows up into the fixed arrow
            assert b[1] - a[3] < clearance - 1.0
