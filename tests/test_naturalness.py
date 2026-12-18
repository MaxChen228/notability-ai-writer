"""nbw score v2 plumbing: label preprocessing keeps content, note split is pinned, engine knobs round-trip."""

import random

import numpy as np
import pytest

from notability_ai.handwriting import engine_knobs
from notability_ai.handwriting.naturalness import SPLITS, _in_test_fold, note_split, prep_label
from notability_ai.handwriting.naturalness_feats import line_feats
from notability_ai.handwriting.route1_bank import LosslessPersonalBank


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
    with engine_knobs.use({"damp_gain": 2}) as k:
        assert k.damp_gain == 2.0 and isinstance(k.damp_gain, float)
        assert engine_knobs.overrides(k)["damp_gain"] == 2.0
    assert engine_knobs.current() == base
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"no_such_knob": 1}')
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"damp_gain": "big"}')
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"size_match_fix": "on"}')
    with pytest.raises(ValueError):
        engine_knobs.from_json('{"jit_trunc": 0}')


def test_size_match_modes():
    bank = LosslessPersonalBank()
    bank.x_height_guide = 13.0
    pool = [{"id": str(i), "h": float(h)} for i, h in enumerate((6, 7, 8, 9, 10, 11, 12, 13, 14, 15))]
    # legacy compares the page-pt target (fs 13 -> 7.5 pt) with card-unit heights: the smallest variants win
    with engine_knobs.use({"size_match_fix": "off"}):
        assert {v["h"] for v in bank._size_preferred(pool, 7.5, 13.0)} == {5 + i for i in range(1, 7)}
    with engine_knobs.use({"size_match_fix": "units"}):  # 7.5 pt / (0.56 * 13 / 13) = 13.4 card units
        assert {v["h"] for v in bank._size_preferred(pool, 7.5, 13.0)} == {10.0, 11.0, 12.0, 13.0, 14.0, 15.0}
    assert engine_knobs.DEFAULT.size_match_fix == "uniform"  # shipped
    assert bank._size_preferred(pool, 7.5, 13.0) == pool


def test_rigid_jitter_truncated_and_off_by_default():
    bank = LosslessPersonalBank(seed=1)
    kn = engine_knobs.from_mapping({"jit_ls": 0.1, "jit_rot": 0.05, "jit_dy": 0.05, "jit_trunc": 1.5})
    for _ in range(500):
        sc, rot, dy = bank._rigid_jitter(kn, 1.0, 0.0, 0.0, 10.0)
        assert abs(np.log(sc)) <= 0.15 + 1e-12 and abs(rot) <= 0.075 + 1e-12 and abs(dy) <= 0.75 + 1e-12
    d = engine_knobs.DEFAULT
    assert not (d.jit_ls or d.jit_rot or d.jit_dy)


def test_line_feats_finite_on_simple_line():
    rng = random.Random(0)
    polys = [[(x + i * 1.2, 0.5 + 0.4 * np.sin(x * 3) + rng.uniform(-0.01, 0.01)) for x in np.linspace(0, 1, 12)] for i in range(5)]
    img = np.zeros((48, 512), np.uint8)
    img[10:30, 5:300] = 255
    f = line_feats(polys, img, "abcde", "math")
    assert f["n_gaps_per_width"] > 0 and np.isfinite(f["turn_mean_abs_deg"]) and np.isfinite(f["start_turn_deg"])


def test_hbar_knobs_validated_and_bars_span_the_chord(monkeypatch):
    from notability_ai.handwriting import hbar_bank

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


def test_hbar_bank_drops_non_bars():
    from notability_ai.handwriting import hbar_bank

    u = np.linspace(0.0, 1.0, 40)
    hooked_bow = np.c_[np.r_[0.04, 0.0, u[1:]], np.r_[0.05, 0.0, 0.04 * np.sin(np.pi * u[1:])]]
    wave = np.c_[u, 0.06 * np.sin(4 * np.pi * u)]  # cursive run / '~': flat, left-to-right, not a bar
    zig = np.c_[np.r_[np.linspace(0, 1, 10), np.linspace(1, 0.1, 10), np.linspace(0.1, 1, 10)], np.r_[np.zeros(10), np.linspace(0, 0.1, 10), np.full(10, 0.1)]]
    assert hbar_bank.is_bar(hooked_bow) and not hbar_bank.is_bar(wave) and not hbar_bank.is_bar(zig)
    b = hbar_bank.Bank([{"len": 10.0, "tilt": 0.0, "uv": a.tolist()} for a in (hooked_bow, wave, zig)])
    assert len(b.uv) == 1


def test_hbar_rule_stays_near_its_chord(monkeypatch):
    from notability_ai.handwriting import hbar_bank

    u = np.linspace(0.0, 1.0, 40)
    deep_bow = np.c_[u, 0.2 * np.sin(np.pi * u)]  # 0.2 * 60pt = 12pt off the chord unclamped
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank([{"len": 60.0, "tilt": 0.1, "uv": deep_bow.tolist()}]))
    p = np.asarray([q[:2] for q in hbar_bank.hand_rule(0.0, 5.0, 60.0, 5.0, random.Random(0), amp=1.5)])
    assert np.abs(p[:, 1] - 5.0).max() <= hbar_bank.MAX_DEV_PT + 1e-9 and np.ptp(p[:, 0]) > 55.0


def test_legacy_knobs_are_the_changed_defaults():
    """LEGACY names exactly the fields whose shipped default differs from the pre-ship engine."""
    leg = engine_knobs.from_mapping(engine_knobs.LEGACY)
    assert set(engine_knobs.overrides(leg)) == set(engine_knobs.LEGACY)
