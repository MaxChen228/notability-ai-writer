"""layout_apply geometry: script siblings must not push each other (review finding), tail moves once per cluster."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.layout_apply import _Line, apply
from notability_ai.route1_bank import LosslessPersonalBank
from notability_ai.tex_box_engine import layout_latex_line_texbox


class StubBank:
    """Only script_dx has a residual (+1 x-height); everything else None."""

    def __init__(self, xe_per_fs=0.55):
        self.data = {"_meta": {"flat": [], "xe_per_fs": xe_per_fs}}

    def estimate(self, q, ctx):
        return (1.0, "*") if q == "script_dx_res" else (None, "none")


def _render(tex):
    bank = LosslessPersonalBank(str(ROOT / "data" / "penmark_card" / "personal_card.json"), seed=0)
    sts, _, _ = layout_latex_line_texbox(tex, 0.0, 0.0, bank, random.Random(3), fontsize=13.0, max_width=1e9)
    return sts


def test_sub_sup_siblings_move_once():
    sts = _render("x_i^2 y")
    before = _Line(sts).units
    rep = {}
    after = _Line(apply(sts, StubBank(), 13.0, report=rep)).units
    xe = rep["xe"]
    left = lambda units, sym: next(u["eng_box"][0] for u in units if u["sym"] == sym)
    for sym in ("i", "2", "y"):
        moved = (left(after, sym) - left(before, sym)) / xe
        assert abs(moved - 1.0) < 0.02, (sym, moved)  # each script +1, tail +1 (not +2)
    assert abs(left(after, "x") - left(before, "x")) < 1e-6


if __name__ == "__main__":
    test_sub_sup_siblings_move_once()
    print("ALL LAYOUT_APPLY TESTS PASSED!")
