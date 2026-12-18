"""Pen-landing hooks and end flicks fitted on the user's real ink (Route 1, off by default).

The card glyphs are slow template writing: their stroke ends are cleaner than the user's notes (start-turn mean
96 deg real vs 73 deg engine on the harvest split). `apply` grafts a short real-shaped hook before a stroke's first
point and/or a flick after its last point. The original Bezier control points are kept exactly (only re-based on
the new origin); the graft is two cubic segments, tangent-continuous where it meets the original stroke (a cusp
when the hook doubles back). Applied once per line (tex_box_engine.layout_latex_line_texbox) from an rng stream
derived from, but not consuming, the line rng, so glyph choices stay identical with hooks on or off. Guards keep
the text legible: no hooks on bare vertical bars, a glyph-bbox overshoot cap, and no hook that nearly touches its
glyph's other ink.

Table (`HOOK_TABLE`, built by `fit` from HARVEST-split notes only, never opt/audit): per stroke end and cell
(flat|other x 8 bins of the body direction next to the end) the add-probability = deficit of P(turn > 60 deg)
between real and engine ink, and real hook shapes (q0 - q2, q1 - q2) in the (u, n) frame of the body direction
u = unit(q4 - q2), in engine units at fontsize 13. Knobs: hooks_scale / flicks_scale multiply the probabilities
(0 = off), hooks_size multiplies the hook size. hook_rules=False / hook_flat=False keep hooks off synthetic rules and
\\vec arrows / off every flat stroke (a curl or flick on a bar reads as '<-', an arrowhead or a vector arrow).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from notability_ai.handwriting import engine_knobs
from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense
from notability_ai.handwriting.strokes import stroke_as_segs
from notability_ai.paths import HOOK_TABLE

REF_FS = 13.0
TURN_T = 60.0
MAX_ARC_FS = 0.3  # hook arc <= 0.3 * fontsize (~p99 of the real hooks) ...
MAX_ARC_STROKE = 0.5  # ... and <= half the stroke's own arc length
SCRIPT_SHRINK = 0.7  # per ^/_ nesting level
# Legibility guards (a hook must not turn a glyph into another one or add a comma-like mark next to it):
BBOX_CAP = 0.10  # a hook may stick out of its glyph's ink bbox by at most 10% of the glyph size
NO_HOOK_SYMS = frozenset("|+‖∣∥")  # bare vertical bars: a curl at the end reads as ] [ J or + -> t / f
GAP_FRAC = 0.15  # drop a hook that runs within 15% of the glyph size of its glyph's other ink (c -> o, u -> o) ...
GAP_KEEP = 0.5  # ... and closer than half the clearance its anchor point already had
RULE_ACCENTS = frozenset("⃗")  # accents drawn as rules (knob hook_rules=False leaves them unhooked)
BRACKETS = frozenset("()[]{}")  # knob hook_brackets=False: a curl at the end of ')' reads as J, of '(' as C / L
SMALL_ROLES = frozenset("^_nd")  # scripts and fraction numerators / denominators (knob hook_small)


@lru_cache(maxsize=4)
def _table(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table() -> dict:
    if not HOOK_TABLE.exists():
        raise FileNotFoundError(
            f"hooks_scale/flicks_scale > 0 needs the fitted hook table {HOOK_TABLE}; build it with `uv run python -m notability_ai.handwriting.stroke_hooks`"
        )
    return _table(str(HOOK_TABLE))


def _is_rule(st: dict[str, Any], cls: str) -> bool:
    """Synthetic rule (fraction / overline / radical bar, \\xrightarrow parts) or a \\vec arrow stroke."""
    return st.get("sym") in RULE_ACCENTS or ("pts" in st and (cls == "flat" or st.get("sym") == "→"))


def _bin(u: np.ndarray) -> int:
    return int(((math.degrees(math.atan2(u[1], u[0])) + 22.5) % 360) // 45)


def _cls(q: np.ndarray, flat_dx: float, flat_ratio: float) -> str:
    dx, dy = float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1]))
    return "flat" if dx > flat_dx and dy < flat_ratio * dx else "other"


def _at_arc(q: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    i = int(np.searchsorted(cum, s))
    return q[min(i, len(q) - 1)]


def _hook_rng(rng: random.Random) -> random.Random:
    """Independent stream derived from the line rng WITHOUT consuming it (base glyph choices stay identical)."""
    return random.Random(hashlib.sha1(repr(rng.getstate()).encode()).hexdigest())


def _pick(cell: dict | None, scale: float, rng: random.Random) -> list[float] | None:
    if not cell or not cell["hooks"] or scale <= 0:
        return None
    if rng.random() >= min(1.0, cell["p"] * scale):
        return None
    return rng.choice(cell["hooks"])


def _graft_pts(s: np.ndarray, u: np.ndarray, hook: list[float], k: float) -> tuple[np.ndarray, np.ndarray]:
    n = np.array([-u[1], u[0]])
    return s + k * (hook[0] * u + hook[1] * n), s + k * (hook[2] * u + hook[3] * n)


def _limit(s: np.ndarray, h0: np.ndarray, h1: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray]:
    arc = float(np.linalg.norm(h0 - h1) + np.linalg.norm(h1 - s))
    if arc <= cap or arc <= 1e-9:
        return h0, h1
    f = cap / arc
    return s + (h0 - s) * f, s + (h1 - s) * f


def _fit_bbox(s: np.ndarray, h0: np.ndarray, h1: np.ndarray, bb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shrink the hook toward its anchor `s` (inside the glyph) until it overshoots the glyph bbox by <= BBOX_CAP."""
    allowed = BBOX_CAP * max(bb[2] - bb[0], bb[3] - bb[1])
    ov = max(0.0, *(float(v) for h in (h0, h1) for v in (bb[0] - h[0], h[0] - bb[2], bb[1] - h[1], h[1] - bb[3])))
    if ov <= allowed:
        return h0, h1
    f = allowed / ov  # overshoot is convex and 0 at s, so scaling by f keeps it <= allowed
    return s + (h0 - s) * f, s + (h1 - s) * f


def _closes_gap(s: np.ndarray, h0: np.ndarray, h1: np.ndarray, ink: np.ndarray, size: float) -> bool:
    """True when the hook would nearly touch other ink of its glyph (closing an opening or adding a crossing)."""
    if not len(ink):
        return False
    d_s = float(np.min(np.linalg.norm(ink - s, axis=1)))
    hp = np.array([h0, h1, 0.5 * (h0 + h1), 0.5 * (h1 + s)])
    d_h = float(np.min(np.linalg.norm(ink[None, :, :] - hp[:, None, :], axis=2)))
    return d_h < GAP_FRAC * size and d_h < GAP_KEEP * d_s


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else fallback


def apply(strokes: list[dict[str, Any]], fontsize: float, rng: random.Random) -> list[dict[str, Any]]:
    """Strokes with fitted hooks/flicks grafted on; returns `strokes` unchanged when both knobs are 0."""
    kn = engine_knobs.current()
    if kn.hooks_scale <= 0 and kn.flicks_scale <= 0:
        return strokes
    tb = table()
    hr = _hook_rng(rng)
    km = float(tb["k_med"])
    dense = [sample_bezier_stroke_dense(stroke_as_segs(st), step_pt=0.25)[:, :2] for st in strokes]
    glyph_bb: dict[Any, np.ndarray] = {}
    for st, q in zip(strokes, dense):
        if st.get("gid") is not None and len(q):
            b = np.r_[q.min(0), q.max(0)]
            o = glyph_bb.get(st["gid"])
            glyph_bb[st["gid"]] = b if o is None else np.r_[np.minimum(o[:2], b[:2]), np.maximum(o[2:], b[2:])]
    by_gid: dict[Any, list[int]] = {}
    for i, st in enumerate(strokes):
        if st.get("gid") is not None:
            by_gid.setdefault(st["gid"], []).append(i)
    out = []
    for i, (st, q) in enumerate(zip(strokes, dense)):
        if len(q) < 3 or st.get("sym") in NO_HOOK_SYMS:
            out.append(st)
            continue
        depth = min(2, sum(c in "^_" for c in st.get("lvl", "")))
        fs_eff = fontsize * SCRIPT_SHRINK**depth
        g = REF_FS / fs_eff  # engine units -> table units
        cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        arc = float(cum[-1])
        step = float(tb["step_pt"]) / km / g  # one real 2pt ingest step, in engine units
        if arc < (tb["min_pts"] - 1) * step:
            out.append(st)
            continue
        c = _cls(q, tb["flat_dx_pt"] / km / g, tb["flat_ratio"])
        if (not kn.hook_rules and _is_rule(st, c)) or (not kn.hook_flat and c == "flat"):
            out.append(st)
            continue
        cap = min(MAX_ARC_FS * fs_eff, MAX_ARC_STROKE * arc)
        bb = glyph_bb.get(st.get("gid"), np.r_[q.min(0), q.max(0)])
        size = float(max(bb[2] - bb[0], bb[3] - bb[1]))
        others = [dense[j] for j in by_gid.get(st.get("gid"), []) if j != i and len(dense[j])]
        k = kn.hooks_size / g
        # knob text_flat_hooks: hooks/flicks on flat strokes of \text runs (E/F/T/I bars, t crossbars) read as arrows
        gain = kn.text_flat_hooks if c == "flat" and "t" in st.get("lvl", "") else 1.0
        # knobs hook_small / hook_brackets: a zero gain still draws (the hook stream stays aligned), then drops
        keep = kn.hook_brackets or st.get("sym") not in BRACKETS
        if SMALL_ROLES.intersection(st.get("lvl", "")):
            keep = keep and kn.hook_small > 0.0
            gain *= kn.hook_small or 1.0
        pre = post = None
        u0 = _unit(_at_arc(q, cum, 2 * step) - q[0], np.array([1.0, 0.0]))
        hook = _pick(tb["cells"]["start"].get(f"{c}:{_bin(u0)}"), kn.hooks_scale * gain, hr)
        if hook is not None and keep:
            pre = _fit_bbox(q[0], *_limit(q[0], *_graft_pts(q[0], u0, hook, k), cap), bb)
            if _closes_gap(q[0], *pre, np.vstack([q[cum > 3 * step], *others]), size):
                pre = None
        u1 = _unit(_at_arc(q, cum, arc - 2 * step) - q[-1], np.array([-1.0, 0.0]))
        flick = _pick(tb["cells"]["end"].get(f"{c}:{_bin(u1)}"), kn.flicks_scale * gain, hr)
        if flick is not None and keep:
            post = _fit_bbox(q[-1], *_limit(q[-1], *_graft_pts(q[-1], u1, flick, k), cap), bb)
            if _closes_gap(q[-1], *post, np.vstack([q[cum < arc - 3 * step], *others]), size):
                post = None
        out.append(_graft(st, stroke_as_segs(st), pre, post, u0, -u1) if (pre is not None or post is not None) else st)
    return out


def _graft(st: dict, segs: dict, pre, post, t0: np.ndarray, t1: np.ndarray) -> dict:
    """Prepend/append the hook as two cubics. `t0` / `t1` = travel direction at the first / last point (fallback when
    the Bezier tangent there is degenerate). Original control points are only translated to the new origin."""
    if "pts" in st:
        pts = list(st["pts"])
        w0, w1 = pts[0][2], pts[-1][2]
        if pre is not None:
            pts = [(float(pre[0][0]), float(pre[0][1]), w0), (float(pre[1][0]), float(pre[1][1]), w0)] + pts
        if post is not None:
            pts = pts + [(float(post[1][0]), float(post[1][1]), w1), (float(post[0][0]), float(post[0][1]), w1)]
        return {**st, "pts": pts}
    ox, oy = float(segs["ox"]), float(segs["oy"])
    cmds = segs["segs"]
    if len(cmds) < 2 or cmds[0][0] != "M" or any(c[0] != "C" for c in cmds[1:]):
        return st
    m, first, last = cmds[0], cmds[1], cmds[-1]
    s0 = np.array([ox + m[1], oy + m[2]])
    se = np.array([ox + last[5], oy + last[6]])
    absc: list[tuple] = [("M", *(pre[0] if pre is not None else s0), m[3])]
    if pre is not None:
        absc += _cubic(*pre, s0, _unit(np.array([ox + first[1], oy + first[2]]) - s0, t0), m[3], start=True)
    absc += [("C", ox + c[1], oy + c[2], ox + c[3], oy + c[4], ox + c[5], oy + c[6], c[7]) for c in cmds[1:]]
    if post is not None:
        absc += _cubic(*post, se, _unit(se - np.array([ox + last[3], oy + last[4]]), t1), last[7], start=False)
    nox, noy = float(absc[0][1]), float(absc[0][2])
    rel = [("M", 0.0, 0.0, absc[0][3])] + [
        ("C", *(float(v) for v in (c[1] - nox, c[2] - noy, c[3] - nox, c[4] - noy, c[5] - nox, c[6] - noy)), c[7]) for c in absc[1:]
    ]
    return {**st, "raw_bezier": (nox, noy, rel)}


def _cubic(h0: np.ndarray, h1: np.ndarray, s: np.ndarray, t: np.ndarray, w: float, start: bool) -> list[tuple]:
    """Catmull-Rom-style cubics through h0 -> h1 -> s (start) or s -> h1 -> h0 (end). `t` = travel direction at s.
    The join at s is tangent-continuous when the hook runs roughly along `t`; a hook that doubles back gets a cusp
    there instead (a pen reversal is a cusp; forcing continuity would draw a loop)."""
    v = h1 - s
    d = float(np.linalg.norm(v)) / 3.0
    # control point next to s: along the stroke tangent if the hook joins smoothly, else straight toward h1 (cusp)
    smooth = float(_unit(-v if start else v, t) @ t) > 0.0
    cs = (s - t * d if start else s + t * d) if smooth else s + v / 3.0
    b = (s - h0) / 6.0 if start else (h0 - s) / 6.0
    if start:
        return [("C", *(h0 + (h1 - h0) / 3.0), *(h1 - b), *h1, w), ("C", *(h1 + b), *cs, *s, w)]
    return [("C", *cs, *(h1 - b), *h1, w), ("C", *(h1 + b), *(h0 - (h0 - h1) / 3.0), *h0, w)]


# ------------------------------------------------------------------ offline fit (harvest split only)
FIT_MAX_HOOKS = 300  # real hook shapes kept per cell
FIT_MIN_N = 40  # a cell needs this many real AND engine stroke ends
FIT_FLAT_DX, FIT_FLAT_RATIO = 6.0, 0.25  # flat stroke (pt): x extent > 6 and y extent < 0.25 * x extent


def _fit_end(q: np.ndarray, rev: bool) -> tuple[int, float, list[float]]:
    """(direction bin, turn angle at the end in degrees, hook (q0 - q2, q1 - q2) in the body's (u, n) frame)."""
    q = q[::-1] if rev else q
    u = q[4] - q[2]
    un = u / max(float(np.linalg.norm(u)), 1e-9)
    n = np.array([-un[1], un[0]])
    a, b = q[1] - q[0], q[3] - q[2]
    turn = float(np.degrees(abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))))
    a0, a1 = q[0] - q[2], q[1] - q[2]
    return _bin(u), turn, [a0 @ un, a0 @ n, a1 @ un, a1 @ n]


def harvest_lines(seed: int = 0) -> list[tuple[float, list[np.ndarray], list[np.ndarray]]]:
    """[(k, real polylines pt, engine polylines * k)] for harvest-split lines written by the CURRENT engine with
    hooks forced off; k = real ink height / engine ink height of the line."""
    from notability_ai.handwriting import naturalness as N

    rows, _ = N.universe("harvest")
    with engine_knobs.use({"hooks_scale": 0.0, "flicks_scale": 0.0}):
        syn = N.synth_seeds(rows, [seed], keep_polys=True)[seed]
    lines = []
    for r, (o, _why) in zip(rows, syn):
        if o is None:
            continue
        k = r["h_pt"] / N.ink_height(o["polys"])
        lines.append((k, [np.asarray(p, float) for p in r["polys"]], [np.asarray(p, float) * k for p in o["polys"]]))
    return lines


def fit(out: Path | None = HOOK_TABLE, seed: int = 0, lines: list | None = None) -> dict:
    """Fit the hook table from harvest-split real ink vs the current engine (`harvest_lines`) writing the same labels.
    Hook shapes are stored in engine units at fontsize 13 (real pt / k). Writes `out` (refuses to overwrite) unless
    out is None."""
    if out is not None and Path(out).exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    lines = harvest_lines(seed) if lines is None else lines
    k_med = float(np.median([k for k, _, _ in lines]))
    rng = np.random.RandomState(0)

    def cls(q: np.ndarray) -> str:
        return _cls(q, FIT_FLAT_DX, FIT_FLAT_RATIO)

    res: dict[str, Any] = {
        "version": 1,
        "source": "data/route2_seq/trajectories_6d.npz, harvest note split only (naturalness.note_split)",
        "units": "engine units at fontsize 13 (real pt / per-line real-to-engine scale)",
        "k_med": round(k_med, 4),
        "turn_thresh_deg": TURN_T,
        "min_pts": 5,
        "step_pt": 2.0,
        "flat_dx_pt": FIT_FLAT_DX,
        "flat_ratio": FIT_FLAT_RATIO,
        "cells": {},
    }
    for side, rev in (("start", False), ("end", True)):
        real: dict[str, list] = {}
        eng: dict[str, list] = {}
        for k, rq, eq in lines:
            kl = k if 1.0 <= k <= 3.2 else k_med
            for q in rq:
                if len(q) >= 5:
                    b, t, h = _fit_end(q, rev)
                    real.setdefault(f"{cls(q)}:{b}", []).append((t, [v / kl for v in h]))
            for q in eq:
                if len(q) >= 5:
                    b, t, _h = _fit_end(q, rev)
                    eng.setdefault(f"{cls(q)}:{b}", []).append(t)
        pooled = {}
        for c in sorted(set(real) | set(eng)):
            rc, ec = real.get(c, []), eng.get(c, [])
            if len(rc) < FIT_MIN_N or len(ec) < FIT_MIN_N:
                continue
            rr = float(np.mean([t > TURN_T for t, _ in rc]))
            re_ = float(np.mean([t > TURN_T for t in ec]))
            hk = [h for t, h in rc if t > TURN_T]
            sel = rng.choice(len(hk), min(FIT_MAX_HOOKS, len(hk)), replace=False) if hk else []
            pooled[c] = {
                "p": round(max(0.0, (rr - re_) / max(1.0 - re_, 1e-6)), 4),
                "r_real": round(rr, 4),
                "r_eng": round(re_, 4),
                "n_real": len(rc),
                "n_eng": len(ec),
                "mean_turn_real": round(float(np.mean([t for t, _ in rc])), 1),
                "mean_turn_eng": round(float(np.mean(ec)), 1),
                "hooks": [[round(float(v), 3) for v in hk[i]] for i in sel],
            }
        res["cells"][side] = pooled
    if out is not None:
        Path(out).write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys

    tb = fit(Path(sys.argv[1]) if len(sys.argv) > 1 else HOOK_TABLE)
    print(json.dumps({"k_med": tb["k_med"], "cells": {s: len(c) for s, c in tb["cells"].items()}}))
