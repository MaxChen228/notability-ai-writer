"""stroke_hooks: off by default, grafts keep the original Bezier, legibility guards hold."""

import random

import numpy as np
import pytest

from notability_ai.handwriting import engine_knobs, stroke_hooks
from notability_ai.handwriting.strokes import stroke_as_segs, stroke_pts
from notability_ai.paths import HOOK_TABLE

DOWN = {"raw_bezier": (5.0, 1.0, [("M", 0.0, 0.0, 1.1), ("C", 0.0, 3.0, 0.5, 6.0, 0.0, 9.0, 1.2), ("C", -0.5, 10.0, 0.0, 11.0, 0.0, 12.0, 0.9)])}


def _abs_ctrl(st):
    ox, oy, cmds = st["raw_bezier"]
    return np.array([[ox + c[k], oy + c[k + 1]] for c in cmds[1:] for k in (1, 3, 5)])


def test_off_by_default_returns_same_strokes():
    sts = [DOWN]
    assert stroke_hooks.apply(sts, 13.0, random.Random(0)) is sts


def test_graft_keeps_original_control_points_and_joins_smoothly():
    s0, se = np.array([5.0, 1.0]), np.array([5.0, 13.0])
    pre = (s0 + [1.2, -2.0], s0 + [0.5, -0.8])  # runs down into s0 along the stroke: smooth join
    post = (se + [1.5, 0.3], se + [0.6, 0.9])
    st = stroke_hooks._graft(DOWN, stroke_as_segs(DOWN), pre, post, np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    A, B = _abs_ctrl(DOWN), _abs_ctrl(st)
    assert len(B) == len(A) + 12  # two cubics per end
    np.testing.assert_allclose(B[6 : 6 + len(A)], A, atol=1e-9)  # original cubics intact, only re-based
    np.testing.assert_allclose(st["raw_bezier"][:2], pre[0])  # new pen-down point = hook start
    np.testing.assert_allclose(B[-1], post[0])  # new pen-up point = flick end
    t_in = B[5] - B[4]  # last control leg into s0
    t_out = A[0] - s0  # original first leg out of s0
    assert abs(float(t_in[0] * t_out[1] - t_in[1] * t_out[0])) < 1e-9 and float(t_in @ t_out) > 0  # tangent-continuous


def test_graft_pts_stroke_prepends_and_appends():
    st = {"pts": [(0.0, 0.0, 1.0), (5.0, 0.0, 1.0)], "width": 0.5}
    out = stroke_hooks._graft(st, stroke_as_segs(st), (np.array([-1.0, 1.0]), np.array([-0.5, 0.2])), None, np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert [p[:2] for p in out["pts"]] == [(-1.0, 1.0), (-0.5, 0.2), (0.0, 0.0), (5.0, 0.0)]


def test_fit_bbox_caps_overshoot():
    bb = np.array([0.0, 0.0, 10.0, 10.0])
    s = np.array([10.0, 5.0])
    h0, h1 = stroke_hooks._fit_bbox(s, s + [4.0, 0.0], s + [2.0, 1.0], bb)
    assert max(h0[0], h1[0]) - 10.0 <= stroke_hooks.BBOX_CAP * 10.0 + 1e-9


@pytest.mark.skipif(not HOOK_TABLE.exists(), reason="fitted hook table (gitignored data/) not present")
def test_apply_deterministic_and_skips_bars():
    sts = [{**DOWN, "gid": 1, "sym": "a"}, {**DOWN, "gid": 2, "sym": "|"}]
    with engine_knobs.use({"hooks_scale": 3.0, "flicks_scale": 3.0}):
        a = stroke_hooks.apply(sts, 13.0, random.Random(7))
        b = stroke_hooks.apply(sts, 13.0, random.Random(7))
    assert len(a) == 2 and a[1] is sts[1]  # bare vertical bar never hooked
    for x, y in zip(a, b):
        np.testing.assert_allclose(stroke_pts(x), stroke_pts(y))
