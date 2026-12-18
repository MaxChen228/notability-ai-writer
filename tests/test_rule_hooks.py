"""F1 math-rule fidelity knobs: bar hooks keep their real size, rules / \\vec stay unhooked, '=' bars stay straight."""

import random
from types import SimpleNamespace

import numpy as np
import pytest

from notability_ai.handwriting import engine_knobs, hbar_bank, stroke_hooks
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.paths import HOOK_TABLE

# a 6pt real bar: pen lands at u=0.15, runs back to u=0 (landing hook), then forward with a slight bow
U = np.r_[0.15, np.linspace(0.0, 1.0, 9)]
V = np.r_[0.04, 0.02 * np.sin(np.linspace(0.0, np.pi, 9))]
HOOKED = {"len": 6.0, "tilt": 0.0, "uv": np.c_[U, V].tolist()}


def _backtrack(p: np.ndarray) -> float:
    dx = np.diff(p[:, 0])
    return float(-dx[dx < 0].sum())


def test_knobs_default_off_and_validated():
    k = engine_knobs.DEFAULT
    assert k.hook_rules and k.hook_flat and k.hbar_hooks == "stretch" and k.hbar_multi_dev == 0.0 and not k.hbar_loose and not k.accent_follow
    for bad in ('{"hook_flat": "none"}', '{"hbar_hooks": "absolute"}'):
        with pytest.raises(ValueError):
            engine_knobs.from_json(bad)


def test_split_hooks_finds_the_core():
    i0, i1 = hbar_bank.split_hooks(np.c_[U, V])
    assert (i0, i1) == (1, len(U) - 1)
    straight = np.c_[np.linspace(0, 1, 8), np.zeros(8)]
    assert hbar_bank.split_hooks(straight) == (0, 7)


def test_abs_hooks_keep_real_size_on_a_long_bar(monkeypatch):
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank([HOOKED]))
    with engine_knobs.use({"hbar_hooks": "stretch"}):
        st = np.asarray(hbar_bank.bar_points(0.0, 0.0, 60.0, 0.0, random.Random(0)))
    with engine_knobs.use({"hbar_hooks": "abs"}):
        ab = np.asarray(hbar_bank.bar_points(0.0, 0.0, 60.0, 0.0, random.Random(0)))
        none = np.asarray(hbar_bank.bar_points(0.0, 0.0, 60.0, 0.0, random.Random(0), hook_scale=0.0))
    with engine_knobs.use({"hbar_hooks": "abs", "hbar_hook_pt": 0.3}):
        capped = np.asarray(hbar_bank.bar_points(0.0, 0.0, 60.0, 0.0, random.Random(0)))
    assert _backtrack(st) == pytest.approx(0.15 * 60.0, rel=0.05)  # legacy: the 0.9pt landing hook grows to 9pt
    assert _backtrack(ab) == pytest.approx(0.15 * 6.0, rel=0.05)  # abs: real size
    assert _backtrack(none) < 1e-9 and _backtrack(capped) <= 0.3 + 1e-9
    for p in (ab, none, capped):  # the core still spans the chord
        assert p[-1, 0] == pytest.approx(60.0, abs=0.5) and abs(p[:, 0].min()) < 1.0


def test_rule_hook_scale_applies_to_hand_rules(monkeypatch):
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank([HOOKED]))
    with engine_knobs.use({"hbar_hooks": "abs", "hbar_rule_hooks": 0.0}):
        p = np.asarray([q[:2] for q in hbar_bank.hand_rule(0.0, 5.0, 40.0, 5.0, random.Random(1))])
    assert _backtrack(p) < 1e-9


def _off_chord(st) -> float:
    ox, oy, cmds = st["raw_bezier"]
    p = np.array([[ox + c[5], oy + c[6]] for c in cmds[1:]])
    return float(np.abs(p[:, 1] - np.interp(p[:, 0], [p[0, 0], p[-1, 0]], [p[0, 1], p[-1, 1]])).max())


def test_hbar_multi_dev_keeps_equals_bars_straight(monkeypatch):
    bow = {"len": 6.0, "tilt": 0.0, "uv": np.c_[np.linspace(0, 1, 9), 0.15 * np.sin(np.linspace(0, np.pi, 9))].tolist()}
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank([bow]))
    bars = [
        {"raw_bezier": (0.0, 0.0, [("M", 0.0, 0.0, 1.1), ("C", 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 1.1)])},
        {"raw_bezier": (0.0, 3.0, [("M", 0.0, 0.0, 1.1), ("C", 2.0, 0.0, 4.0, 0.0, 5.5, 0.0, 1.1)])},
    ]
    dev = {}
    for md in (0.0, 0.1):
        with engine_knobs.use({"hbar_mode": "bank", "hbar_hooks": "abs", "hbar_multi_dev": md}):
            out, _ = LosslessPersonalBank._hand_drawn_bars(SimpleNamespace(rng=random.Random(0)), bars, (0.0, 0.0, 6.0, 3.0), 1.0)
        dev[md] = max(_off_chord(st) for st in out)
    assert dev[0.0] > 0.6 and dev[0.1] <= 0.1 * 3.0 + 0.05  # (+ Catmull-Rom overshoot between samples)


def test_hbar_loose_redraws_hooked_equals_bars_only(monkeypatch):
    straight = {"len": 6.0, "tilt": 0.0, "uv": np.c_[np.linspace(0, 1, 9), np.zeros(9)].tolist()}
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank([straight]))
    clean = {"raw_bezier": (0.0, 0.0, [("M", 0.0, 0.0, 1.1), ("C", 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 1.1)])}
    curled = {"raw_bezier": (0.0, 3.0, [("M", 0.0, 0.0, 1.1), ("C", 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 1.1), ("C", 7.0, 0.0, 7.0, 1.2, 5.5, 1.4, 1.1)])}
    for loose, key, redrawn in ((False, "=", False), (True, "=", True), (True, "→", False)):
        with engine_knobs.use({"hbar_mode": "bank", "hbar_hooks": "abs", "hbar_loose": loose}):
            out, _ = LosslessPersonalBank._hand_drawn_bars(SimpleNamespace(rng=random.Random(0)), [clean, curled], (0.0, 0.0, 7.0, 4.4), 1.0, key=key)
        assert (out[1] is not curled) == redrawn


def test_abs_rule_tilt_stays_near_its_chord(monkeypatch):
    line = np.c_[np.linspace(0, 1, 9), np.zeros(9)].tolist()
    entries = [{"len": 6.0, "tilt": t, "uv": line} for t in (0.4, 0.0, 0.0)]  # median 0: one bar tilted 0.4 rad
    monkeypatch.setattr(hbar_bank, "load", lambda: hbar_bank.Bank(entries))
    with engine_knobs.use({"hbar_hooks": "abs", "hbar_rule_hooks": 0.0}):
        for seed in range(6):
            p = np.asarray([q[:2] for q in hbar_bank.hand_rule(0.0, 5.0, 60.0, 5.0, random.Random(seed))])
            assert np.abs(p[:, 1] - 5.0).max() <= hbar_bank.MAX_DEV_PT + 1e-9


FLAT = {"pts": [(float(x), 0.0, 1.0) for x in np.linspace(0.0, 30.0, 16)], "width": 0.58}


@pytest.mark.skipif(not HOOK_TABLE.exists(), reason="fitted hook table (gitignored data/) not present")
def test_hook_rules_and_flat_modes():
    vec = {**FLAT, "gid": 3, "sym": "⃗"}
    bar = {"raw_bezier": (0.0, 0.0, [("M", 0.0, 0.0, 1.1), ("C", 3.0, 0.0, 6.0, 0.0, 9.0, 0.0, 1.1)]), "gid": 4, "sym": "-"}
    big = {"hooks_scale": 50.0, "flicks_scale": 50.0}
    with engine_knobs.use(big):
        hooked = [stroke_hooks.apply([s], 13.0, random.Random(k))[0] is not s for s in (FLAT, vec) for k in range(5)]
    assert any(hooked)
    with engine_knobs.use({**big, "hook_rules": False}):
        for s in (FLAT, vec):
            for k in range(5):
                assert stroke_hooks.apply([s], 13.0, random.Random(k))[0] is s
    with engine_knobs.use(big):
        assert any(stroke_hooks.apply([bar], 13.0, random.Random(k))[0] is not bar for k in range(5))
    with engine_knobs.use({**big, "hook_flat": False}):
        assert all(stroke_hooks.apply([bar], 13.0, random.Random(k))[0] is bar for k in range(5))


def test_safe_knobs_default_off_and_validated():
    k = engine_knobs.DEFAULT
    assert k.wild_ctx == "all" and k.vec_dev_pt == 0.0 and k.hook_small == 1.0 and k.hook_brackets
    for bad in ('{"wild_ctx": "none"}', '{"vec_dev_pt": -1}', '{"hook_small": -0.5}'):
        with pytest.raises(ValueError):
            engine_knobs.from_json(bad)


def test_vec_dev_pt_caps_bank_vec_shafts(monkeypatch):
    wavy = {"len": 8.0, "tilt": 0.0, "uv": np.c_[np.linspace(0.0, 1.0, 12), 0.2 * np.sin(np.linspace(0.0, 2 * np.pi, 12))].tolist()}
    monkeypatch.setattr(hbar_bank, "load", lambda *a: hbar_bank.Bank([wavy]))
    bank = LosslessPersonalBank(None)
    cell = SimpleNamespace(gx=0.0, g_base_y=0.0, fs=13.0, pen_width=lambda f: 0.6, stroke=lambda pts, w: {"pts": pts, "width": w})

    def dev(knobs):
        with engine_knobs.use({"hbar_mode": "bank", "hbar_amp": 1.5, **knobs}):
            sts, _ = bank._draw_vec_arrow("⃗", cell)
        y = np.asarray([p[1] for p in sts[0]["pts"]])
        return float(np.abs(y - y[0]).max())

    assert dev({}) > 1.0
    assert dev({"vec_dev_pt": 0.4}) <= 0.4 + 0.05


@pytest.mark.skipif(not HOOK_TABLE.exists(), reason="fitted hook table (gitignored data/) not present")
def test_hook_small_and_brackets_drop_hooks_only_there():
    curve = {"pts": [(float(np.sin(t) * 3.0), float(-6.0 + 12.0 * t / np.pi), 1.0) for t in np.linspace(0.0, np.pi, 24)], "width": 0.58}
    big = {"hooks_scale": 50.0, "flicks_scale": 50.0}
    paren = {**curve, "gid": 1, "sym": ")"}
    small = {**curve, "gid": 2, "sym": "2", "lvl": "d"}
    for s in (paren, small):
        with engine_knobs.use(big):
            assert any(stroke_hooks.apply([s], 13.0, random.Random(k))[0] is not s for k in range(8))
    with engine_knobs.use({**big, "hook_brackets": False, "hook_small": 0.0}):
        for s in (paren, small):
            assert all(stroke_hooks.apply([s], 13.0, random.Random(k))[0] is s for k in range(8))
        plain = {**curve, "gid": 3, "sym": "2"}
        assert any(stroke_hooks.apply([plain], 13.0, random.Random(k))[0] is not plain for k in range(8))


@pytest.mark.parametrize(
    "latex,want",
    [(r"\frac{1}{2}", True), (r"\vec{B}", True), (r"\hat{x}", True), (r"\overrightarrow{OA}", True), (r"\overline{AB}", False)],
)
def test_wild_free_vlists(latex, want):
    from notability_ai.handwriting import tex_box_engine as T

    root = T._mt_parser.parse(f"${latex}$", T._mt_fonts, 13.0, dpi=72)
    found = []

    def walk(n):
        if isinstance(n, T.Vlist):
            found.append(T._wild_free_vlist(n))
        for ch in getattr(n, "children", None) or []:
            walk(ch)

    walk(root)
    assert any(found) == want
