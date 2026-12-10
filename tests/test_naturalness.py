"""nbw score v2 plumbing: label preprocessing keeps content, note split is pinned, engine knobs round-trip."""

import random

import numpy as np
import pytest

from notability_ai import engine_knobs
from notability_ai.naturalness import SPLITS, _in_test_fold, note_split, prep_label
from notability_ai.naturalness_feats import line_feats


@pytest.mark.parametrize(
    "label,kind,want",
    [
        (r"\frac12 e^{2x}", "math", r"\frac{1}{2} e^{2x}"),
        (r"\dfrac13x+\frac1{x+1}", "math", r"\dfrac{1}{3}x+\frac{1}{x+1}"),
        (r"\frac{\sqrt{2}}{3}", "math", r"\frac{\sqrt{2}}{3}"),
        (r"2-\sqrt5=\sqrt 5", "math", r"2-\sqrt{5}=\sqrt{5}"),
        (r"x \ge 1, y\le 2, \left( \leq", "math", r"x \geq 1, y\leq 2, \left( \leq"),
        (r"the value \(x^2\) is", "mixed", r"the value $x^2$ is"),
        ("How to prove this?", "en", "How to prove this?"),
    ],
)
def test_prep_label_fixes_syntax_only(label, kind, want):
    assert prep_label(label, kind) == want


@pytest.mark.parametrize(
    "label,kind", [("A?=3", "math"), ("the (?) devoted", "en"), (r"a \\ b", "math"), (r"\frac{}{3}", "math"), ("x\ny", "math"), ("e^{-\x0crac{1}{2}}", "math")]
)
def test_prep_label_excludes_garbled(label, kind):
    assert prep_label(label, kind) is None


def test_note_split_pinned():
    # changing SPLIT_SALT/buckets silently would move lines between opt/audit/harvest (leakage across experiments)
    got = [note_split(f"note-{i}") for i in range(2000)]
    assert set(got) == set(SPLITS)
    share = {s: got.count(s) / len(got) for s in SPLITS}
    assert abs(share["opt"] - 0.4) < 0.04 and abs(share["audit"] - 0.3) < 0.04
    assert [note_split(f"note-{i}") for i in range(8)] == ["opt", "opt", "audit", "harvest", "audit", "audit", "audit", "opt"]
    assert sum(_in_test_fold(0, f"l_{i:06d}") for i in range(5000)) == pytest.approx(1000, abs=100)


def test_knobs_default_scope_and_validation():
    base = engine_knobs.current()
    with engine_knobs.use({"damp_gain": 1}) as k:
        assert k.damp_gain == 1.0 and isinstance(k.damp_gain, float)
        assert engine_knobs.overrides(k)["damp_gain"] == 1.0
    assert engine_knobs.current() == base
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"no_such_knob": 1}')
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"damp_gain": "big"}')


def test_line_feats_finite_on_simple_line():
    rng = random.Random(0)
    polys = [[(x + i * 1.2, 0.5 + 0.4 * np.sin(x * 3) + rng.uniform(-0.01, 0.01)) for x in np.linspace(0, 1, 12)] for i in range(5)]
    img = np.zeros((48, 512), np.uint8)
    img[10:30, 5:300] = 255
    f = line_feats(polys, img, "abcde", "math")
    assert f["n_gaps_per_width"] > 0 and np.isfinite(f["turn_mean_abs_deg"]) and np.isfinite(f["start_turn_deg"])


def test_hbar_knobs_validated_and_bars_span_the_chord(monkeypatch):
    from notability_ai import hbar_bank

    assert not engine_knobs.DEFAULT.hbar("rules") and not engine_knobs.DEFAULT.hbar("glyphs")
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"hbar_mode": "banks"}')
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"hbar_scope": "everything"}')
    k = engine_knobs.from_json('{"hbar_mode": "bank", "hbar_scope": "rules"}')
    assert k.hbar("rules") and not k.hbar("glyphs")
    # a hooked, bowed stroke: the landing hook backtracks, the end flicks up
    u = np.r_[0.04, 0.0, np.linspace(0.02, 1.0, 30)]
    v = np.r_[0.05, 0.0, 0.03 * np.sin(np.linspace(0, np.pi, 30))]
    v[-1] -= 0.06
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank([{"len": 10.0, "tilt": 0.0, "uv": np.c_[u, v].tolist()}]))
    rng = random.Random(0)
    for amp in (0.0, 1.0):
        p = np.asarray(hbar_bank.bar_points(5.0, 2.0, 45.0, 2.0, rng, amp=amp))
        assert np.ptp(p[:, 0]) == pytest.approx(40.0, rel=0.02) and abs(p[:, 0].min() - 5.0) < 0.5
        assert (np.ptp(p[:, 1]) < 1e-9) if amp == 0.0 else (np.ptp(p[:, 1]) > 1.0)
