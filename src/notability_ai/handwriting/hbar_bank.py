"""Hand-drawn horizontal bars from the user's own ink (experiment E2, knob `hbar_mode="bank"`).

Real horizontal strokes (=, -, +, fraction bars, arrow shafts) carry a landing hook, a lift-off flick,
backtracking and a bow; the card's '=' / '-' and the synthesized rules are nearly ruler-straight
(straightness 0.98-0.997 vs 0.90 real). The bank holds flat strokes harvested from HARVEST-split notes only
(never opt/audit), de-tilted and normalized to unit x-extent; a bar of any length is drawn by picking a
bank stroke of similar length and stretching it along the target chord.

Bank file (`data/penmark_card/hbar_bank.json`, built by `python -m notability_ai.handwriting.hbar_bank`):
  entries[i] = {len: x-extent in engine pt (fontsize 13), tilt: fitted angle (rad, y down), uv: [[u, v], ...]}
  u = position along the fitted line / extent (0..1, may overshoot on backtracks), v = offset / extent.
"""

from __future__ import annotations

import bisect
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from notability_ai.handwriting import engine_knobs
from notability_ai.paths import HBAR_BANK

BANK_PATH = HBAR_BANK
FLAT_YX = 0.25  # flat stroke: y extent < FLAT_YX * x extent (same rule as the naturalness flat-stroke feature)
MIN_W_OVER_H = 0.25  # ... and x extent > MIN_W_OVER_H * line ink height
K_NEAREST = 24  # sample among the K bank strokes nearest in log length
MAX_DEV_PT = 2.0  # rules: max distance (pt) of a bank rule from its chord (tilt + bow + hooks); fraction margin is 3.5pt
STEP_PT = 0.8  # output sampling step (engine pt); real ink is sampled at 2pt of note scale (~1.1 engine pt)


CORE_DEG = 60.0  # hbar_hooks="abs": an end segment > 60 deg off the chord belongs to a hook ...
HOOK_MAX_ARC = 0.35  # ... up to 35% of the stroke's arc per end
MAX_BACKTRACK = 0.45  # bar: total leftward travel (hooks) <= this * extent; above = loops / Z strokes
MAX_WIGGLE = 0.03  # bar: core (12-88% arc) |dv| total - 2 * core v-range <= this; above = waves, cursive runs


def is_bar(uv: np.ndarray) -> bool:
    """A harvested flat stroke that reads as one bar (hooks and a bow allowed, no waves / loops / zigzags).

    The build filter (flat y/x, mostly left-to-right) also admits cursive runs ("ww", "m") and scribbles; stretched
    over a radical or fraction rule they become a squiggle through the content, so they are dropped at load."""
    du = np.diff(uv[:, 0])
    seg = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    if float(-du[du < 0].sum()) > MAX_BACKTRACK:
        return False
    v = uv[(cum >= 0.12 * cum[-1]) & (cum <= 0.88 * cum[-1]), 1]
    return len(v) < 2 or float(np.abs(np.diff(v)).sum()) - 2.0 * float(np.ptp(v)) <= MAX_WIGGLE


class Bank:
    def __init__(self, entries: list[dict]):
        entries = sorted((e for e in entries if is_bar(np.asarray(e["uv"], dtype=np.float64))), key=lambda e: e["len"])
        self.loglen = [math.log(e["len"]) for e in entries]
        self.uv = [np.asarray(e["uv"], dtype=np.float64) for e in entries]
        tilts = [float(e["tilt"]) for e in entries]
        # keep only the tilt VARIATION: the median includes the writer's page/line skew, which the line layout owns
        med = float(np.median(tilts))
        self.tilt = [t - med for t in tilts]

    def pick(self, length: float, rng: random.Random) -> tuple[np.ndarray, float, float]:
        """A bank stroke of similar length: (uv, tilt, x-extent in engine pt)."""
        i = bisect.bisect_left(self.loglen, math.log(max(length, 1e-3)))
        lo = max(0, min(i - K_NEAREST // 2, len(self.loglen) - K_NEAREST))
        j = lo + rng.randrange(min(K_NEAREST, len(self.loglen)))
        return self.uv[j], self.tilt[j], math.exp(self.loglen[j])


@lru_cache(maxsize=2)
def load(path: str = str(BANK_PATH)) -> Bank:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"hbar bank {p} missing; build it with `uv run python -m notability_ai.handwriting.hbar_bank`")
    return Bank(json.loads(p.read_text(encoding="utf-8"))["entries"])


def _resample(uv: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] < 1e-9:
        return np.repeat(uv[:1], n, axis=0)
    t = np.linspace(0.0, cum[-1], n)
    return np.c_[np.interp(t, cum, uv[:, 0]), np.interp(t, cum, uv[:, 1])]


def pressure_env(t: float) -> float:
    """Same asymmetric landing -> body -> lift-off envelope as the synthetic rule."""
    if t < 0.14:
        return 0.84 + 0.28 * (t / 0.14)
    if t > 0.82:
        return 1.12 - 0.42 * ((t - 0.82) / 0.18)
    return 1.10


def split_hooks(uv: np.ndarray) -> tuple[int, int]:
    """(i0, i1): the bar core uv[i0 : i1 + 1] between the pen-landing hook and the lift-off flick.

    An end segment belongs to a hook while it runs more than CORE_DEG off the chord direction (a reversal or a
    tick); each hook may take at most HOOK_MAX_ARC of the stroke's arc. (0, len - 1) when no core is left."""
    d = np.diff(uv, axis=0)
    seg = np.linalg.norm(d, axis=1)
    off = np.abs(np.degrees(np.arctan2(d[:, 1], d[:, 0]))) > CORE_DEG
    budget = HOOK_MAX_ARC * float(seg.sum())
    i0 = 0
    while i0 < len(off) and off[i0] and seg[: i0 + 1].sum() <= budget:
        i0 += 1
    i1 = len(uv) - 1
    while i1 > 0 and off[i1 - 1] and seg[i1 - 1 :].sum() <= budget:
        i1 -= 1
    return (i0, i1) if i1 - i0 >= 2 else (0, len(uv) - 1)


def _cap_reach(h: np.ndarray, cap: float) -> np.ndarray:
    r = float(np.linalg.norm(h, axis=1).max()) if len(h) else 0.0
    return h * (cap / r) if cap > 0.0 and r > cap else h


def _abs_hooks(uv: np.ndarray, ext: float, length: float, n: int, amp: float, scale: float, cap: float) -> tuple[np.ndarray, np.ndarray, slice]:
    """hbar_hooks="abs": the core stretched to the chord (0..length, residual * amp), hooks at real absolute size.

    Returns (a, b) along / off the chord with a in [0, length] for the core, and the core's index slice."""
    i0, i1 = split_hooks(uv)
    pa, pb = uv[i0], uv[i1]
    span = float(pb[0] - pa[0])
    if span < 0.2:  # degenerate core: whole stroke stretched as before
        i0, i1, pa, pb, span = 0, len(uv) - 1, uv[0], uv[-1], max(1e-6, float(uv[-1, 0] - uv[0, 0]))
    core = _resample(uv[i0 : i1 + 1], n)
    cu = (core[:, 0] - pa[0]) / span
    cv = (core[:, 1] - (pa[1] + (pb[1] - pa[1]) * cu)) / span  # residual about the core's own chord
    a_core = cu * length
    b_core = amp * cv * length
    th = math.atan2(float(pb[1] - pa[1]), span)  # core chord angle in the bank frame -> hooks rotate with it
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    pre = _cap_reach(((uv[:i0] - pa) * ext) @ rot.T * scale, cap)
    post = _cap_reach(((uv[i1 + 1 :] - pb) * ext) @ rot.T * scale, cap)
    a = np.r_[pre[:, 0], a_core, length + post[:, 0]]
    b = np.r_[pre[:, 1], b_core, post[:, 1]]
    return a, b, slice(len(pre), len(pre) + n)


def bar_points(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    rng: random.Random,
    amp: float = 1.0,
    keep_tilt: bool = True,
    max_dev: float | None = None,
    hook_scale: float | None = None,
) -> list[tuple[float, float]]:
    """A harvested bar stretched so its x-extent spans (x1, y1) -> (x2, y2).

    amp blends the residual with the straight chord (0 = straight, 1 = the real stroke). keep_tilt adds the
    real stroke's own tilt (synthetic rules); glyph strokes already carry the card's tilt, so they pass False.
    max_dev (pt) scales the off-chord displacement down so no point leaves the chord by more than that (the
    residual is stored relative to the extent, so a hook or bow on a long fraction bar / vinculum would otherwise
    grow with the bar and reach into its content).
    Knob hbar_hooks="abs" stretches only the core and keeps the end hooks at their real size (see _abs_hooks)
    times hook_scale (None = knob hbar_hook_scale).
    """
    kn = engine_knobs.current()
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, math.hypot(dx, dy))
    uv, tilt, ext = load().pick(length, rng)
    n = max(8, min(400, int(length * 1.15 / STEP_PT)))
    t = amp * tilt if keep_tilt else 0.0
    core = slice(None)  # the points max_dev measures: all of them, or the core only when the hooks are absolute
    if kn.hbar_hooks == "abs":
        a_c, v0, core = _abs_hooks(uv, ext, length, n, amp, kn.hbar_hook_scale if hook_scale is None else hook_scale, kn.hbar_hook_pt)
        u0 = a_c - 0.5 * length
    else:
        uv = _resample(uv, n)
        straight = np.c_[np.linspace(0.0, 1.0, n), np.zeros(n)]
        uv = straight + amp * (uv - straight)
        u0 = (uv[:, 0] - 0.5) * length
        v0 = uv[:, 1] * length
    # chord frame (tilt rotates about the midpoint): a along the chord, b off it
    a = u0 * math.cos(t) - v0 * math.sin(t)
    b = u0 * math.sin(t) + v0 * math.cos(t)
    if max_dev is not None:  # tilt + bow (+ hooks unless absolute) stay within max_dev of the chord
        dev = float(np.abs(b[core]).max())
        if dev > max_dev:
            b = b * (max_dev / dev)
    ang = math.atan2(dy, dx)
    ca, sa = math.cos(ang), math.sin(ang)
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return [(mx + p * ca - q * sa, my + p * sa + q * ca) for p, q in zip(a, b)]


def hand_rule(
    x1: float, y1: float, x2: float, y2: float, rng: random.Random, amp: float = 1.0, max_dev: float = MAX_DEV_PT
) -> list[tuple[float, float, float]]:
    """Drop-in for strokes.synthesize_hand_rule in bank mode: (x, y, pressure) points."""
    pts = bar_points(x1, y1, x2, y2, rng, amp=amp, keep_tilt=True, max_dev=max_dev, hook_scale=engine_knobs.current().hbar_rule_hooks)
    n = len(pts)
    return [(x, y, max(0.55, pressure_env(i / (n - 1)) + rng.uniform(-0.04, 0.04))) for i, (x, y) in enumerate(pts)]


# ------------------------------------------------------------------ build (harvest split only)
def _normalize(p: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Left-to-right flat stroke -> (uv about the fitted line, x-extent, tilt) or None."""
    if p[-1, 0] <= p[0, 0]:
        return None
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]
    nrm = np.array([-d[1], d[0]])
    a = (p - c) @ d
    b = (p - c) @ nrm
    ext = float(a.max() - a.min())
    if ext < 1e-6:
        return None
    u = (a - a.min()) / ext
    v = b / ext
    return np.c_[u, v], ext, float(math.atan2(d[1], d[0]))


def build(out: Path = BANK_PATH) -> dict:
    """Harvest flat strokes from HARVEST-split math/mixed lines; lengths converted to engine pt per line."""
    from statistics import median

    from notability_ai.handwriting import naturalness as N
    from notability_ai.handwriting.layout_fit import _reset_bank
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    rows, _ = N.universe("harvest", label_fix=True, pen=N.PEN_PX)
    rows = [r for r in rows if r["kind"] in ("math", "mixed")]
    bank = LosslessPersonalBank(str(N.CARD), seed=0)
    scales: dict[str, float] = {}
    for r in rows:
        _reset_bank(bank, f"hbar:{r['id']}")
        try:
            sts, _, _ = layout_latex_line_texbox(r["latex"], 0.0, 0.0, bank, random.Random(r["id"]), fontsize=13.0, max_width=1e9)
        except Exception:
            continue
        if sts:
            ys = np.concatenate([N.sample_bezier_stroke_dense(N.stroke_as_segs(s), step_pt=0.5)[:, 1] for s in sts])
            if np.ptp(ys) > 1.0:
                scales[r["id"]] = float(np.ptp(ys)) / r["h_pt"]
    med_scale = median(scales.values())
    entries = []
    for r in rows:
        P = [np.asarray(p, dtype=np.float64) for p in r["polys"]]
        h = r["h_pt"]
        sc = scales.get(r["id"], med_scale)
        for p in P:
            if len(p) < 3:
                continue
            wx, wy = np.ptp(p[:, 0]), np.ptp(p[:, 1])
            L = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            if wx <= MIN_W_OVER_H * h or wy >= FLAT_YX * wx or wx / L < 0.5:
                continue
            nz = _normalize(p)
            if nz is None:
                continue
            uv, ext, tilt = nz
            entries.append({"len": round(ext * sc, 3), "tilt": round(tilt, 4), "line": r["id"], "uv": np.round(uv, 4).tolist()})
    obj = {
        "version": 1,
        "source": "naturalness.universe('harvest'), kinds math/mixed, flat strokes drawn left-to-right",
        "n_lines": len(rows),
        "median_engine_scale": round(med_scale, 4),
        "entries": entries,
    }
    out.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    load.cache_clear()
    return {"path": str(out), "entries": len(entries), "lines": len(rows), "median_engine_scale": med_scale}


if __name__ == "__main__":
    print(json.dumps(build()))
