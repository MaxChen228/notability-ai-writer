"""Interpretable per-line features, real vs engine (`nbw score --diag-feats`): a low-noise proxy next to the CNN AUC.

Each line is normalized to ink height 1 (y down). Per feature and slice (all / en / math / mixed / frac / script) the
report gives real median, engine median, two-sample KS and the direction-free single-feature AUC
(max(AUC, 1-AUC); 0.5 = the feature alone cannot tell the sides apart). Ported from the 2026-12 naturalness study.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.stats import ks_2samp, rankdata

from notability_ai.handwriting.naturalness import SLICES, _core_ratio

GROUPS = {"all": lambda r: True, **SLICES}
_NCHAR_STRIP = re.compile(r"\s|\\[A-Za-z]+|[{}$^_]")


def _norm(polys) -> tuple[list[np.ndarray], float]:
    P = [np.asarray(p, float) for p in polys]
    allp = np.vstack(P)
    x0, y0 = allp.min(0)
    h = max(allp[:, 1].max() - y0, 1e-6)
    return [(p - [x0, y0]) / h for p in P], h


def _xgaps(P) -> np.ndarray:
    iv = sorted((p[:, 0].min(), p[:, 0].max()) for p in P)
    gaps, cur = [], iv[0][1]
    for a, b in iv[1:]:
        if a > cur:
            gaps.append(a - cur)
        cur = max(cur, b)
    return np.array(gaps)


def _core_band(P, bins: int = 60) -> tuple[float, float]:
    y = np.concatenate([p[:, 1] for p in P])
    hst, _ = np.histogram(y, bins=bins, range=(0, 1))
    hst = np.convolve(hst, np.ones(3) / 3, mode="same")
    m = int(hst.argmax())
    thr = 0.35 * hst[m]
    lo = hi = m
    while lo > 0 and hst[lo - 1] > thr:
        lo -= 1
    while hi < bins - 1 and hst[hi + 1] > thr:
        hi += 1
    return lo / bins, (hi + 1) / bins


def _turns(p: np.ndarray) -> np.ndarray:
    d = np.diff(p, axis=0)
    t = np.diff(np.arctan2(d[:, 1], d[:, 0]))
    return (t + np.pi) % (2 * np.pi) - np.pi


def _end_turn(p: np.ndarray) -> float:
    a, b = p[1] - p[0], p[3] - p[2]
    return abs(float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))


def _slant(segs: np.ndarray) -> float:
    """Length-weighted lean (deg, + = rightward) of near-vertical segments, all oriented upward."""
    u = segs.copy()
    u[u[:, 1] > 0] *= -1
    return float(np.average(np.degrees(np.arctan2(u[:, 0], -u[:, 1])), weights=np.linalg.norm(u, axis=1)))


def line_feats(polys, img: np.ndarray, label: str, kind: str) -> dict[str, float]:
    P, _ = _norm(polys)
    allp = np.vstack(P)
    w = float(allp[:, 0].max())
    nan = float("nan")
    f: dict[str, float] = {"aspect": w}
    nchar = max(len(_NCHAR_STRIP.sub("", label)), 1)
    f["width_per_char"] = w / nchar
    f["core_ratio_raster"] = _core_ratio(img)
    lo, hi = _core_band(P)
    f["core_frac"], f["asc_frac"], f["desc_frac"] = hi - lo, lo, 1 - hi
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in P])
    f["ink_len_per_width"] = L.sum() / max(w, 1e-3)
    f["raster_ink_frac"] = float((img > 0).mean()) / max(min(w * 40 + 8, 512) / 512, 1e-3)
    f["strokes_per_width"] = len(P) / max(w, 1e-3)
    f["strokes_per_char"] = len(P) / nchar
    f["stroke_len_med"] = float(np.median(L))
    f["stroke_len_cv"] = float(L.std() / max(L.mean(), 1e-6))
    f["stroke_len_p90"] = float(np.percentile(L, 90))
    f["stroke_h_med"] = float(np.median([np.ptp(p[:, 1]) for p in P]))
    f["frac_tiny_strokes"] = float((L < 0.15).mean())
    chord = np.array([np.linalg.norm(p[-1] - p[0]) for p in P])
    f["straightness_med"] = float(np.median(chord / np.maximum(L, 1e-6)))
    g = _xgaps(P)
    f["n_gaps_per_width"] = len(g) / max(w, 1e-3)
    f["gap_med"] = float(np.median(g)) if len(g) else 0.0
    f["gap_p90"] = float(np.percentile(g, 90)) if len(g) else 0.0
    f["gap_total_frac"] = float(g.sum()) / max(w, 1e-3)
    nw = len(label.split())
    if kind == "en" and nw >= 2 and len(g) >= nw:
        gs = np.sort(g)[::-1]
        f["word_gap"] = float(gs[: nw - 1].mean())
        f["letter_gap"] = float(np.median(gs[nw - 1 :])) if len(gs) > nw - 1 else 0.0
    else:
        f["word_gap"] = f["letter_gap"] = nan
    segs = np.vstack([np.diff(p, axis=0) for p in P])
    vert = np.abs(segs[:, 1]) > 1.5 * np.abs(segs[:, 0])
    f["slant_deg"] = _slant(segs[vert]) if vert.sum() else nan
    ps = []
    for p in P:
        d = np.diff(p, axis=0)
        v = np.abs(d[:, 1]) > 1.5 * np.abs(d[:, 0])
        if v.sum() >= 2 and np.abs(d[v, 1]).sum() > 0.15:
            ps.append(_slant(d[v]))
    f["slant_std_strokes"] = float(np.std(ps)) if len(ps) >= 3 else nan
    # baseline wobble / skew from the 85th-percentile y in unit-wide x bins
    xs, ys = allp[:, 0], allp[:, 1]
    cx, cy = [], []
    for a in np.arange(0, w, 1.0):
        s = (xs >= a) & (xs < a + 1.0)
        if s.sum() >= 8:
            cx.append(a + 0.5)
            cy.append(np.percentile(ys[s], 85))
    if len(cx) >= 3:
        c = np.polyfit(cx, cy, 1)
        f["baseline_wobble"] = float(np.std(np.array(cy) - np.polyval(c, cx)))
        f["baseline_skew_deg"] = float(np.degrees(np.arctan(c[0])))
    else:
        f["baseline_wobble"] = f["baseline_skew_deg"] = nan
    # curvature / jerk (both sides are sampled at the same arc-length step after normalization)
    T = [_turns(p) for p in P if len(p) >= 4]
    if T:
        t = np.concatenate(T)
        f["turn_mean_abs_deg"] = float(np.degrees(np.abs(t).mean()))
        f["sharp_corner_frac"] = float((np.abs(t) > np.radians(60)).mean())
        j = np.concatenate([np.diff(x) for x in T if len(x) >= 2])
        f["ang_jerk_deg"] = float(np.degrees(np.abs(j).mean())) if len(j) else nan
        f["pts_per_stroke"] = float(np.mean([len(p) for p in P]))
    else:
        f["turn_mean_abs_deg"] = f["sharp_corner_frac"] = f["ang_jerk_deg"] = f["pts_per_stroke"] = nan
    # horizontal bars (fraction lines / minus / equals) and flat strokes
    bars = [(p, li) for p, li in zip(P, L) if li > 0.25 and np.ptp(p[:, 1]) < 0.12 * max(np.ptp(p[:, 0]), 1e-6) and np.ptp(p[:, 0]) / li > 0.9]
    f["n_hbars_per_width"] = len(bars) / max(w, 1e-3)
    f["hbar_len_med"] = float(np.median([np.ptp(p[:, 0]) for p, _ in bars])) if bars else nan
    f["bar_straightness"] = float(np.median([np.ptp(p[:, 0]) / li for p, li in bars])) if bars else nan
    hb = [(p, li) for p, li in zip(P, L) if np.ptp(p[:, 0]) > 0.25 and np.ptp(p[:, 1]) < 0.25 * np.ptp(p[:, 0])]
    f["flatstroke_straightness"] = float(np.median([np.ptp(p[:, 0]) / li for p, li in hb])) if hb else nan
    f["flatstroke_yx"] = float(np.median([np.ptp(p[:, 1]) / np.ptp(p[:, 0]) for p, _ in hb])) if hb else nan
    cs, tt = [], []
    for p in P:
        if len(p) >= 4:
            t = _turns(p)
            st = np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
            cs.append(np.abs(t).mean() / max(st, 1e-6) * np.hypot(np.ptp(p[:, 0]), np.ptp(p[:, 1])))
            tt.append(np.degrees(np.abs(t).sum()))
    f["curv_x_size"] = float(np.median(cs)) if cs else nan
    f["total_turn_per_stroke"] = float(np.median(tt)) if tt else nan
    f["jerk_over_turn"] = f["ang_jerk_deg"] / f["turn_mean_abs_deg"] if f["turn_mean_abs_deg"] else nan
    # endpoints (pen-landing hooks, end flicks): angle between segment 0 and segment 2 from each stroke end
    ends = [p for p in P if len(p) >= 4]
    f["start_turn_deg"] = float(np.degrees(np.mean([_end_turn(p) for p in ends]))) if ends else nan
    f["end_turn_deg"] = float(np.degrees(np.mean([_end_turn(p[::-1]) for p in ends]))) if ends else nan
    cf = max(f["core_frac"], 1e-3)
    f["asc_over_core"] = f["asc_frac"] / cf
    f["desc_over_core"] = f["desc_frac"] / cf
    f["width_per_char_xh"] = f["width_per_char"] / cf
    f["letter_gap_xh"] = f["letter_gap"] / cf
    f["word_gap_xh"] = f["word_gap"] / cf
    f["stroke_h_med_xh"] = f["stroke_h_med"] / cf
    return f


def _auc1(a: np.ndarray, b: np.ndarray) -> float:
    rk = rankdata(np.r_[a, b])
    auc = (rk[len(a) :].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))
    return float(max(auc, 1 - auc))


def report(pairs: list[tuple[dict, dict]], top: int = 8, min_n: int = 20) -> dict:
    """pairs: (real row with polys/img/label_eff/kind/id, engine render with polys/img), possibly several seeds per id.
    Real lines are counted once per id; engine renders are pooled over seeds."""
    real_f: dict[str, tuple[dict, dict]] = {}
    eng: list[tuple[dict, dict]] = []
    for r, e in pairs:
        if r["id"] not in real_f:
            real_f[r["id"]] = (r, line_feats(r["polys"], r["img"], r["label_eff"], r["kind"]))
        eng.append((r, line_feats(e["polys"], e["img"], r["label_eff"], r["kind"])))
    names = list(next(iter(real_f.values()))[1])
    out: dict = {"n": {}, "all": {}, "top": {}}
    for gname, sel in GROUPS.items():
        R = [f for r, f in real_f.values() if sel(r)]
        E = [f for r, f in eng if sel(r)]
        out["n"][gname] = [len(R), len(E)]
        rows = []
        for c in names:
            a = np.array([f[c] for f in R], float)
            b = np.array([f[c] for f in E], float)
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) < min_n or len(b) < min_n:
                continue
            rows.append([c, round(float(np.median(a)), 4), round(float(np.median(b)), 4), round(float(ks_2samp(a, b).statistic), 4), round(_auc1(a, b), 4)])
        if gname == "all":
            out["all"] = {c: v for c, *v in rows}
            out["ks_mean"] = round(float(np.mean([r[3] for r in rows])), 4) if rows else None
        out["top"][gname] = sorted(rows, key=lambda r: -r[3])[:top]
    return out
