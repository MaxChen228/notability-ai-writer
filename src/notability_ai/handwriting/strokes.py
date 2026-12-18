"""Stroke geometry shared by the layout, rendering and naturalness modules.

A stroke is either `{"pts": [(x, y, w), ...]}` (polyline) or `{"raw_bezier": (ox, oy, cmds)}` (native cubic Bezier).
"""

import math
import random
from typing import Any

import numpy as np

from notability_ai.handwriting import engine_knobs, hbar_bank
from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense


def shift_stroke_xy(st: dict[str, Any], dx: float, dy: float = 0.0) -> dict[str, Any]:
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return st
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        return {**st, "raw_bezier": (ox + dx, oy + dy, cmds)}
    return {**st, "pts": [(x + dx, y + dy, w) for x, y, w in st["pts"]]}


def scale_stroke_xy(st: dict[str, Any], sf: float, ax: float, ay: float) -> dict[str, Any]:
    """Uniform scale by `sf` about (ax, ay); Bezier control points scale exactly (lossless), pen width is kept."""
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        ncmds = [(c[0], *(v * sf for v in c[1:-1]), c[-1]) for c in cmds]
        return {**st, "raw_bezier": (ax + (ox - ax) * sf, ay + (oy - ay) * sf, ncmds)}
    return {**st, "pts": [(ax + (x - ax) * sf, ay + (y - ay) * sf, w) for x, y, w in st["pts"]]}


def shift_stroke_x(st: dict[str, Any], dx: float) -> dict[str, Any]:
    return shift_stroke_xy(st, dx, 0.0)


def synthesize_hand_rule(x1: float, y1: float, x2: float, y2: float, rng: random.Random) -> list[tuple[float, float, float]]:
    """
    Organic hand-drawn horizontal stroke (fraction bar, radical overbar, underline):
    Uses sqrt(length)-scaled forearm-sliding low-frequency waves so even 400pt-wide fraction bars
    have authentic human wrist drift & asymmetric pen-down -> firm middle -> light lift-off pressure!
    """
    dx, dy = x2 - x1, y2 - y1
    kn = engine_knobs.current()
    if kn.hbar("rules") and abs(dy) < abs(dx):
        return hbar_bank.hand_rule(x1, y1, x2, y2, rng, amp=kn.hbar_amp)
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length  # unit normal
    n = max(8, min(44, int(length / 5.0)))
    scale_len = math.sqrt(max(0.5, length / 55.0))
    # Gentle primary wrist arc + slight upward/downward natural drift + 2-harmonic forearm slide
    bow = rng.uniform(-1.55, 1.55) * min(2.8, scale_len)
    tilt = rng.uniform(-1.8, 1.4) * min(2.6, scale_len)
    wob1_a = rng.uniform(0.35, 0.82) * min(2.2, scale_len)
    wob1_f = rng.uniform(1.9, 3.2)
    wob1_p = rng.uniform(0.0, 2.0 * math.pi)
    wob2_a = rng.uniform(0.18, 0.45) * min(1.8, max(0.0, (length - 90.0) / 110.0))
    wob2_f = rng.uniform(3.8, 5.4)
    wob2_p = rng.uniform(0.0, 2.0 * math.pi)
    sx = rng.uniform(-0.9, 0.9)
    ex = rng.uniform(-0.8, 1.4)
    pts = []
    for i in range(n + 1):
        t = i / n
        env = math.sin(math.pi * t)
        perp = bow * env + tilt * (t - 0.5) + wob1_a * math.sin(wob1_f * math.pi * t + wob1_p) * env + wob2_a * math.sin(wob2_f * math.pi * t + wob2_p) * env
        px = x1 + sx * (1.0 - t) + (dx + ex) * t + nx * perp
        py = y1 + dy * t + ny * perp
        # Asymmetric real Apple Pencil pressure: firm landing -> rich body -> light flick lift-off
        if t < 0.14:
            p_env = 0.84 + 0.28 * (t / 0.14)
        elif t > 0.82:
            p_env = 1.12 - 0.42 * ((t - 0.82) / 0.18)
        else:
            p_env = 1.10 + 0.08 * math.sin(2.5 * math.pi * t + wob1_p)
        w = p_env + rng.uniform(-0.04, 0.04)
        pts.append((px, py, max(0.55, w)))
    return pts


def synthesize_answer_box(x0: float, y0: float, x1: float, y1: float, rng: random.Random) -> list[list[tuple[float, float, float]]]:
    x0 -= 6.0
    x1 += 6.0
    y0 -= 5.0
    y1 += 5.0
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = []
    for i in range(4):
        p0, p1 = corners[i], corners[i + 1]
        out.append(synthesize_hand_rule(p0[0], p0[1], p1[0], p1[1], rng))
    return out


def sample_bezier_stroke_arclen(st: dict[str, Any], n_samples: int = 16) -> list[tuple[float, float, float]] | None:
    """Sample a raw_bezier stroke into `n_samples` uniform arc-length (x, y, w) points."""
    ox, oy = float(st["ox"]), float(st["oy"])
    dense: list[tuple[float, float, float]] = []
    cx, cy, cw = ox, oy, 1.0
    for seg in st.get("segs", []):
        op = seg[0]
        if op == "M":
            cx, cy, cw = ox + seg[1], oy + seg[2], float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.1
            dense.append((cx, cy, cw))
        elif op == "C":
            x1, y1 = ox + seg[1], oy + seg[2]
            x2, y2 = ox + seg[3], oy + seg[4]
            x3, y3 = ox + seg[5], oy + seg[6]
            w3 = float(seg[7]) if 0.2 < float(seg[7]) < 5.0 else 1.1
            for k in range(1, 7):
                t = k / 6.0
                u = 1.0 - t
                px = u * u * u * cx + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3
                py = u * u * u * cy + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3
                pw = cw + (w3 - cw) * t
                dense.append((px, py, pw))
            cx, cy, cw = x3, y3, w3
        elif op == "L":
            x1, y1 = ox + seg[1], oy + seg[2]
            w1 = float(seg[3]) if 0.2 < float(seg[3]) < 5.0 else 1.1
            for k in range(1, 4):
                t = k / 3.0
                dense.append((cx + (x1 - cx) * t, cy + (y1 - cy) * t, cw + (w1 - cw) * t))
            cx, cy, cw = x1, y1, w1
    if len(dense) < 2:
        return None
    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]))
    total = cum[-1]
    if total < 1e-4:
        return [dense[0]] * n_samples
    out = []
    j = 0
    for k in range(n_samples):
        target = total * (k / (n_samples - 1))
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        span = max(1e-6, cum[j + 1] - cum[j])
        a = (target - cum[j]) / span
        p0, p1 = dense[j], dense[j + 1]
        out.append((p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a, p0[2] + (p1[2] - p0[2]) * a))
    return out


def stroke_as_segs(st: dict) -> dict:
    if "pts" in st:
        p = st["pts"]
        return {"ox": p[0][0], "oy": p[0][1], "segs": [["M", 0.0, 0.0, 1.0]] + [["L", x - p[0][0], y - p[0][1], 1.0] for x, y, _ in p[1:]]}
    ox, oy, cmds = st["raw_bezier"]
    return {"ox": ox, "oy": oy, "segs": [list(c) for c in cmds]}


def stroke_pts(st: dict) -> np.ndarray:
    return sample_bezier_stroke_dense(stroke_as_segs(st), step_pt=0.5)[:, :2]


def ink_bbox(strokes: list[dict]) -> tuple[float, float, float, float]:
    P = np.vstack([stroke_pts(st) for st in strokes])
    return float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())
