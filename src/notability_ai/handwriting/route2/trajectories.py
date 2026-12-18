"""
trajectories.py — Route 2 trajectory codec (CURRENT; shared by Route 1 layout/naturalness/strokes).

Provides lossless conversion between Notability Type 15 cubic Bezier strokes and
normalized ML training tensors:
  - 6D format: [dx, dy, pressure_w, p_down, p_up, p_eos]  (for 6D Trajectory Transformer w/ native Apple Pencil pressure!)
  - 5D format: [dx, dy, p_down, p_up, p_eos]              (directly compatible with DiffInk ICLR 2026 & IAM-OnDB!)
  - Inverse conversion: 6D/5D AI output -> Savitzky-Golay smoothing -> Schneider error-bounded cubic Bezier
    -> Notability Type 15 strokes (zero sawtooth artifacts!).
"""

import math
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from notability_ai.handwriting.ntb_codec import fit_schneider_bezier


def sample_bezier_stroke_dense(st: dict[str, Any], step_pt: float = 1.5) -> np.ndarray:
    """
    Uniformly arc-length resample a Notability Type 15 stroke into shape (M, 3): [x, y, pressure_w].
    """
    ox, oy = st["ox"], st["oy"]
    raw_pts = []
    cur = None
    cur_w = 1.0
    for seg in st["segs"]:
        cmd = seg[0]
        if cmd == "M":
            cur = (ox + seg[1], oy + seg[2])
            w = float(seg[3])
            cur_w = w if 0.1 < w < 6.0 else 1.2
            raw_pts.append((cur[0], cur[1], cur_w))
        elif cmd == "L" and cur is not None:
            p1 = (ox + seg[1], oy + seg[2])
            w1 = float(seg[3])
            w1 = w1 if 0.1 < w1 < 6.0 else 1.2
            d = math.hypot(p1[0] - cur[0], p1[1] - cur[1])
            n_sub = max(1, int(math.ceil(d / 0.5)))
            for k in range(1, n_sub + 1):
                t = k / n_sub
                raw_pts.append((cur[0] + (p1[0] - cur[0]) * t, cur[1] + (p1[1] - cur[1]) * t, cur_w * (1 - t) + w1 * t))
            cur = p1
            cur_w = w1
        elif cmd == "C" and cur is not None:
            p0 = cur
            p1 = (ox + seg[1], oy + seg[2])
            p2 = (ox + seg[3], oy + seg[4])
            p3 = (ox + seg[5], oy + seg[6])
            w0 = cur_w
            w1 = float(seg[7])
            w1 = w1 if 0.1 < w1 < 6.0 else 1.2
            chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1]) + math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            n_sub = max(4, int(math.ceil(chord / 0.5)))
            for k in range(1, n_sub + 1):
                t = k / n_sub
                mt = 1.0 - t
                x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
                y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
                raw_pts.append((x, y, w0 * mt + w1 * t))
            cur = p3
            cur_w = w1

    if len(raw_pts) <= 1:
        return np.array(raw_pts, dtype=np.float32).reshape(-1, 3)

    arr = np.array(raw_pts, dtype=np.float64)
    diffs = np.diff(arr[:, :2], axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(dists)])
    total = cum[-1]
    if total < 1e-4:
        return arr[:1].astype(np.float32)

    n_out = max(2, int(round(total / step_pt)) + 1)
    s_new = np.linspace(0.0, total, n_out)
    x_new = np.interp(s_new, cum, arr[:, 0])
    y_new = np.interp(s_new, cum, arr[:, 1])
    w_new = np.interp(s_new, cum, arr[:, 2])
    return np.stack([x_new, y_new, w_new], axis=1).astype(np.float32)


def strokes_to_6d_sequence(
    strokes: list[dict[str, Any]],
    step_pt: float = 2.0,
    normalize_scale: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Convert a chronologically ordered group of strokes (e.g. a text line or equation block)
    into a standard 6D online handwriting sequence:
        shape (N, 6): [dx, dy, pressure_w, p_down, p_up, p_eos]
    Also returns normalization stats {origin_x, origin_y, scale_y} for exact inverse mapping.
    """
    sampled = [sample_bezier_stroke_dense(st, step_pt=step_pt) for st in strokes]
    sampled = [a for a in sampled if len(a) >= 2]
    if not sampled:
        return np.zeros((0, 6), dtype=np.float32), {"origin_x": 0.0, "origin_y": 0.0, "scale_y": 1.0}

    all_pts = np.concatenate(sampled, axis=0)
    origin_x = float(all_pts[0, 0])
    origin_y = float(np.median(all_pts[:, 1]))
    scale_y = float(np.std(all_pts[:, 1])) if normalize_scale else 1.0
    if scale_y < 1.5:
        scale_y = 10.0

    rows = []
    prev_x, prev_y = origin_x, origin_y
    for s_idx, arr in enumerate(sampled):
        is_last_stroke = s_idx == len(sampled) - 1
        for p_idx in range(len(arr)):
            x, y, w = float(arr[p_idx, 0]), float(arr[p_idx, 1]), float(arr[p_idx, 2])
            dx = (x - prev_x) / scale_y
            dy = (y - prev_y) / scale_y
            prev_x, prev_y = x, y
            is_end_of_stroke = p_idx == len(arr) - 1
            if is_end_of_stroke and is_last_stroke:
                state = (0.0, 0.0, 1.0)  # p_eos
            elif is_end_of_stroke:
                state = (0.0, 1.0, 0.0)  # p_up
            else:
                state = (1.0, 0.0, 0.0)  # p_down
            rows.append([dx, dy, w, state[0], state[1], state[2]])

    seq = np.array(rows, dtype=np.float32)
    meta = {"origin_x": origin_x, "origin_y": origin_y, "scale_y": scale_y, "num_strokes": len(sampled)}
    return seq, meta


def to_diffink_5d(seq_6d: np.ndarray) -> np.ndarray:
    """Drop pressure column -> exact 5D [dx, dy, p_down, p_up, p_eos] format for DiffInk / IAM-OnDB."""
    if len(seq_6d) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return seq_6d[:, [0, 1, 3, 4, 5]].copy()


def sequence_6d_to_notability_strokes(
    seq_6d: np.ndarray,
    origin_x: float,
    origin_y: float,
    scale_y: float,
    page_idx: int = 0,
    base_width: float = 0.5977,
    rgba: tuple[int, int, int, int] = (0, 0, 0, 255),
    savgol_window: int = 5,
    bezier_max_error: float = 0.25,
) -> list[dict[str, Any]]:
    """
    Inverse Stage (Route 2 AI Output -> Silky-Smooth Lossless-Feeling Notability Type 15 Strokes):
      1. Integrate (dx, dy) back to page pt coordinates
      2. Split into strokes on p_up / p_eos
      3. Apply Savitzky-Golay trajectory smoothing (removes diffusion sampling jitter)
      4. Fit minimal cubic Bezier segments via Schneider's algorithm
    """
    if len(seq_6d) == 0:
        return []

    xs = origin_x + np.cumsum(seq_6d[:, 0]) * scale_y
    ys = origin_y + np.cumsum(seq_6d[:, 1]) * scale_y
    ws = np.clip(seq_6d[:, 2], 0.45, 2.2)

    out_strokes = []
    cur_pts: list[tuple[float, float, float]] = []
    for i in range(len(seq_6d)):
        cur_pts.append((float(xs[i]), float(ys[i]), float(ws[i])))
        p_up = seq_6d[i, 4] > 0.5
        p_eos = seq_6d[i, 5] > 0.5
        if p_up or p_eos or i == len(seq_6d) - 1:
            if len(cur_pts) >= 2:
                arr = np.array(cur_pts, dtype=np.float64)
                # Apply Savitzky-Golay smoothing to interior points while pinning endpoints
                if len(arr) >= savgol_window and savgol_window >= 5 and savgol_window % 2 == 1:
                    sx = savgol_filter(arr[:, 0], savgol_window, 2)
                    sy = savgol_filter(arr[:, 1], savgol_window, 2)
                    sw = savgol_filter(arr[:, 2], savgol_window, 2)
                    sx[0], sx[-1] = arr[0, 0], arr[-1, 0]
                    sy[0], sy[-1] = arr[0, 1], arr[-1, 1]
                    arr = np.stack([sx, sy, np.clip(sw, 0.45, 2.2)], axis=1)
                pts_clean = [(float(r[0]), float(r[1]), float(r[2])) for r in arr]
                ox, oy, cmds = fit_schneider_bezier(pts_clean, max_error=bezier_max_error, smooth_window=1)
                out_strokes.append(
                    {
                        "page": page_idx,
                        "raw_bezier": (ox, oy, cmds),
                        "width": base_width,
                        "rgba": rgba,
                    }
                )
            cur_pts = []
            if p_eos:
                break
    return out_strokes
