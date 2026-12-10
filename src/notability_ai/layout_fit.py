"""Analysis-by-synthesis layout fitting: where did the user actually put each glyph?

For each real handwritten line (data/route2_seq: OCR'd label + trajectory) the engine composes the same label;
every unit (a card glyph, or one engine-drawn construct: radical, tall delimiter, arrow, fraction bar) is then
moved and scaled until the engine ink lies on the real ink. Nothing is learned; it is a geometric fit.

Stage 1 (global): one isotropic glyph scale s plus a spacing stretch (kx, ky) of the unit *positions*, so
systematic spacing differences show up as kx/ky instead of distorting glyph shapes.
Stage 2 (per unit): coarse-to-fine pattern search over (dx, dy, log scale) minimising
  unit forward mean + reverse mean over the real ink nearest to the unit   (both capped, per-unit normalised)
  + LAMBDA * (dx^2 + dy^2) / h^2 + MU * ls^2
so a unit's prior weight does not grow with the length of its line.

Measurements come from the REAL ink: after fitting, every real point is assigned to its nearest unit (within the
cap) and `real_box` is the extent of those points. Units are judged individually (`unit_ok`); line-level `ok`
is kept only as a summary, so large-but-real deviations inside imperfect lines are not filtered away.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from . import naturalness as N

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "layout_fit"  # derived from personal data -> gitignored
CAP = 0.25            # distance cap, in line-ink heights
LAMBDA = 0.02         # displacement prior weight (per unit)
MU = 0.05             # log-scale prior weight (per unit)
ACCEPT = 0.045        # line summary threshold: max(forward, reverse) mean residual / h
UNIT_MAX_RES = 0.06   # unit_ok: forward and reverse residual / h below this ...
UNIT_MIN_REAL = 4     # ... with at least this many real points assigned, and not censored
K_RANGE = (0.4, 2.5)   # plausible spacing stretch kx, ky; outside it the line is a mis-fit (e.g. two rows)
LINE_MAX_RES = 0.1     # units in lines with max(fwd, rev) above this are never unit_ok
UNIT_MIN_IOU = 0.5     # padded IoU between the user's ink box and the fitted glyph box (shape agreement)
IOU_PAD = 0.05         # box padding (in h) so thin glyphs (-, 1, bars) are not penalised
REACH = 0.7           # |dx|, |dy| (in h) or |log scale| at/above this = search hit its limit (censored)
DENSE_PT = 0.5        # resampling step for distance computations (pt)
STEPS = ((0.15, 0.15), (0.07, 0.07), (0.03, 0.03))


# ------------------------------------------------------------------ geometry helpers
def _densify(poly: np.ndarray, step: float) -> np.ndarray:
    if len(poly) < 2:
        return poly
    seg = np.diff(poly, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    out = [poly[:1]]
    for i in range(len(seg)):
        n = max(1, int(np.ceil(L[i] / step)))
        t = np.arange(1, n + 1)[:, None] / n
        out.append(poly[i] + seg[i] * t)
    return np.concatenate(out)


def engine_units(strokes: List[dict]) -> List[Tuple[str, Optional[int], np.ndarray]]:
    """Tagged strokes grouped by gid (card glyphs and tagged constructs); any untagged stroke is its own '_struct'."""
    from .route2_trajectories import sample_bezier_stroke_dense

    units: List[Tuple[str, Optional[int], List[np.ndarray]]] = []
    for st in strokes:
        arr = sample_bezier_stroke_dense(N._stroke_as_segs(st), step_pt=DENSE_PT)[:, :2].astype(np.float64)
        if len(arr) < 2:
            continue
        gid, sym = st.get("gid"), st.get("sym")
        if gid is not None and units and units[-1][1] == gid:
            units[-1][2].append(arr)
        else:
            units.append((sym if gid is not None else "_struct", gid, [arr]))
    return [(s, g, np.concatenate(a)) for s, g, a in units]


def _capped(tree: cKDTree, q: np.ndarray, cap: float) -> np.ndarray:
    d, _ = tree.query(q, distance_upper_bound=cap)
    return np.minimum(d, cap)


# ------------------------------------------------------------------ stage 2: per-unit fit
class _Fit:
    def __init__(self, real_pts: np.ndarray, units: List[np.ndarray], h: float):
        self.R = real_pts
        self.rtree = cKDTree(real_pts)
        self.h = h
        self.cap = CAP * h
        self.base = [u.copy() for u in units]
        self.cent = [u.mean(0) for u in units]
        self.p = np.zeros((len(units), 3))
        self.pts = [u.copy() for u in units]
        self.dr = np.stack([self._rev(u) for u in self.pts])  # (units, R): real pts -> each unit

    def _xf(self, i: int, p) -> np.ndarray:
        return self.cent[i] + (self.base[i] - self.cent[i]) * np.exp(p[2]) + p[:2]

    def _rev(self, pts: np.ndarray) -> np.ndarray:
        return _capped(cKDTree(pts), self.R, self.cap)

    def _term(self, pts: np.ndarray, rev: np.ndarray, others: np.ndarray, p) -> float:
        """Unit objective: own forward mean + reverse mean over the real points this unit is nearest to."""
        fwd = _capped(self.rtree, pts, self.cap).mean()
        mine = rev < others
        rv = rev[mine].mean() if mine.any() else self.cap
        return (fwd + rv) / self.h + LAMBDA * (p[0] ** 2 + p[1] ** 2) / self.h ** 2 + MU * p[2] ** 2

    def _others(self, i: int) -> np.ndarray:
        if len(self.base) == 1:
            return np.full(len(self.R), self.cap * 2)
        order = np.argsort(self.dr, axis=0)[:2]  # nearest / second nearest unit per real point
        first = self.dr[order[0], np.arange(len(self.R))]
        second = self.dr[order[1], np.arange(len(self.R))]
        return np.where(order[0] == i, second, first)

    def refine(self, passes: int = 6) -> None:
        for st_xy, st_s in STEPS:
            for _ in range(passes):
                improved = False
                for i in range(len(self.base)):
                    others = self._others(i)
                    cur = self._term(self.pts[i], self.dr[i], others, self.p[i])
                    best = None
                    for k, delta in ((0, st_xy * self.h), (1, st_xy * self.h), (2, st_s)):
                        for sgn in (-1.0, 1.0):
                            q = self.p[i].copy()
                            q[k] += sgn * delta
                            pts = self._xf(i, q)
                            rev = self._rev(pts)
                            t = self._term(pts, rev, others, q)
                            if t < cur - 1e-6 and (best is None or t < best[0]):
                                best = (t, q, pts, rev)
                    if best is not None:
                        _, self.p[i], self.pts[i], self.dr[i] = best
                        improved = True
                if not improved:
                    break


# ------------------------------------------------------------------ stage 1: global fit
def _global_transform(units: List[np.ndarray], g: np.ndarray) -> List[np.ndarray]:
    """g = (log s, log kx, log ky, tx, ty): glyphs scaled by s about their centres; centres by s*(kx, ky)."""
    s, kx, ky = np.exp(g[:3])
    out = []
    for u in units:
        c = u.mean(0)
        c2 = c * s * np.array([kx, ky]) + g[3:]
        out.append(c2 + (u - c) * s)
    return out


def _global_align(real_pts: np.ndarray, units: List[np.ndarray], h: float) -> np.ndarray:
    allp = np.concatenate(units)
    r0, r1 = real_pts.min(0), real_pts.max(0)
    e0, e1 = allp.min(0), allp.max(0)
    s = (r1[1] - r0[1]) / max(e1[1] - e0[1], 1e-3)
    kx = ((r1[0] - r0[0]) / max(e1[0] - e0[0], 1e-3)) / s
    g = np.array([np.log(s), np.log(np.clip(kx, K_RANGE[0] * 1.1, K_RANGE[1] / 1.1)), 0.0, 0.0, 0.0])
    t0 = np.concatenate(_global_transform(units, g)).min(0)
    g[3:] = r0 - t0
    rtree = cKDTree(real_pts)
    cap = CAP * h

    lo, hi = np.log(K_RANGE[0]), np.log(K_RANGE[1])

    def cost(q):
        if not (lo <= q[1] <= hi and lo <= q[2] <= hi):
            return np.inf
        pts = np.concatenate(_global_transform(units, q))
        return _capped(rtree, pts, cap).mean() + _capped(cKDTree(pts), real_pts, cap).mean()

    c = cost(g)
    for st_s, st_t in ((0.2, 0.2 * h), (0.08, 0.08 * h), (0.03, 0.03 * h)):
        for _ in range(15):
            best = None
            for k, d in ((0, st_s), (1, st_s), (2, st_s), (3, st_t), (4, st_t)):
                for sgn in (-1.0, 1.0):
                    q = g.copy()
                    q[k] += sgn * d
                    cq = cost(q)
                    if cq < c - 1e-9 and (best is None or cq < best[0]):
                        best = (cq, q)
            if best is None:
                break
            c, g = best
    return g


def fit_line(real_polys: List[np.ndarray], strokes: List[dict]) -> Optional[Dict]:
    units = engine_units(strokes)
    if not units:
        return None
    R = np.concatenate([_densify(np.asarray(p, dtype=np.float64), DENSE_PT) for p in real_polys])
    h = float(R[:, 1].max() - R[:, 1].min())
    raw = [u[2] for u in units]
    g = _global_align(R, raw, h)
    fit = _Fit(R, _global_transform(raw, g), h)
    fit.refine()

    owner = np.argmin(fit.dr, axis=0)
    owned = fit.dr[owner, np.arange(len(R))] < fit.cap
    fwd_all = np.concatenate([_capped(fit.rtree, p, fit.cap) for p in fit.pts])
    fwd = float(fwd_all.mean() / h)
    rev = float(fit.dr.min(0).mean() / h)
    out_units = []
    for i, ((sym, gid, eng), pts, q) in enumerate(zip(units, fit.pts, fit.p)):
        mine = owned & (owner == i)
        fr = float(_capped(fit.rtree, pts, fit.cap).mean() / h)
        rr = float(fit.dr[i, mine].mean() / h) if mine.any() else CAP
        censored = bool(max(abs(q[0]), abs(q[1])) / h >= REACH - 1e-9 or abs(q[2]) >= REACH - 1e-9)
        rb = R[mine]
        e0, e1 = eng.min(0), eng.max(0)
        f0, f1 = pts.min(0), pts.max(0)
        out_units.append({
            "i": i, "sym": sym, "gid": gid,
            "eng_box": [round(float(v), 2) for v in (*e0, *e1)],   # engine frame (pt @ fs 13, after engine drift)
            "fit_box": [round(float(v), 2) for v in (*f0, *f1)],   # fitted engine ink, real-line pt frame
            "real_box": [round(float(v), 2) for v in (*rb.min(0), *rb.max(0))] if len(rb) else None,  # user's ink
            "n_real": int(mine.sum()),
            "d": [round(float(q[0] / h), 4), round(float(q[1] / h), 4), round(float(q[2]), 4)],
            "r": round(fr, 4), "rr": round(rr, 4), "censored": censored,
        })
    return qualify({"h": round(h, 3), "global": {"s": round(float(np.exp(g[0])), 4), "kx": round(float(np.exp(g[1])), 4),
                                                 "ky": round(float(np.exp(g[2])), 4)},
                    "fwd": round(fwd, 4), "rev": round(rev, 4), "units": out_units})


def _padded_iou(a, b, pad: float) -> float:
    if a is None:
        return 0.0
    a = (a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad)
    b = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def qualify(rec: Dict) -> Dict:
    """(Re)compute line `ok` and per-unit `unit_ok` from stored fit fields (single source of the acceptance rule)."""
    g = rec["global"]
    k_edge = any(min(abs(np.log(g[k]) - np.log(K_RANGE[0])), abs(np.log(g[k]) - np.log(K_RANGE[1]))) < 0.05
                 for k in ("kx", "ky"))
    line_usable = max(rec["fwd"], rec["rev"]) <= LINE_MAX_RES and not k_edge
    rec["ok"] = bool(max(rec["fwd"], rec["rev"]) <= ACCEPT and not k_edge)
    pad = IOU_PAD * rec["h"]
    for u in rec["units"]:
        u["iou"] = round(_padded_iou(u["real_box"], u["fit_box"], pad), 3)
        u["unit_ok"] = bool(line_usable and u["r"] < UNIT_MAX_RES and u["rr"] < UNIT_MAX_RES
                            and u["n_real"] >= UNIT_MIN_REAL and not u["censored"] and u["iou"] >= UNIT_MIN_IOU)
    return rec


def requalify(fits: Path = None) -> Dict:
    """Re-apply `qualify` to an existing fits.jsonl (after changing thresholds) without refitting."""
    fits = fits or OUT_DIR / "fits.jsonl"
    recs = [json.loads(l) for l in open(fits, encoding="utf-8")]
    recs = [qualify(r) if "units" in r else r for r in recs]
    fits.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    return summarize(recs)


# ------------------------------------------------------------------ batch
_W: dict = {}


def _init_worker():
    from .route1_bank import LosslessPersonalBank

    _W["bank"] = LosslessPersonalBank(str(ROOT / "data" / "penmark_card" / "personal_card.json"), seed=0)
    _W["seqs"] = np.load(N.SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)


def _reset_bank(bank, key: str) -> None:
    """Make each line independent of what the worker rendered before (variant LRU + AR(1) motor state)."""
    bank.rng = random.Random(key + "b")
    bank._recent_ids = {}
    bank._motor_rot, bank._motor_shear, bank._motor_aspect, bank._motor_scale = 0.0, 0.0, 1.0, 1.0


def _work(row: dict) -> dict:
    from .tex_box_engine import layout_latex_line_texbox

    rec = {"id": row["id"], "label": row["label"], "kind": row["kind"], "scale_y": row["scale_y"]}
    bank = _W["bank"]
    _reset_bank(bank, row["id"])
    before = sum(bank.missing.values())
    try:
        sts, _, _ = layout_latex_line_texbox(N.engine_latex(row["label"], row["kind"]), 0.0, 0.0, bank,
                                             random.Random(row["id"]), fontsize=13.0, max_width=1e9)
    except Exception as e:
        return {**rec, "skip": f"render_error:{type(e).__name__}", "err": str(e).splitlines()[0][:80] if str(e) else ""}
    if sum(bank.missing.values()) > before:
        return {**rec, "skip": "missing_glyph"}
    polys = [np.asarray(p) for p in N.seq6d_polys(_W["seqs"][row["id"]], float(row["scale_y"]))]
    if not polys:
        return {**rec, "skip": "no_real_ink"}
    res = fit_line(polys, sts)
    return {**rec, **res} if res else {**rec, "skip": "no_engine_ink"}


def candidate_rows(limit: Optional[int] = None) -> List[dict]:
    seqs = np.load(N.SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)
    keys = set(seqs.files)
    rows = []
    for ln in open(N.SEQ_DIR / "lines_labeled.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if N._select(r, keys):
            rows.append({"id": r["id"], "label": r["label"].strip(), "kind": r["kind"],
                         "scale_y": float(r["norm"]["scale_y"])})
    random.Random(0).shuffle(rows)
    return rows[:limit] if limit else rows


def run(limit: Optional[int] = None, workers: int = 8, out: Path = OUT_DIR / "fits.jsonl") -> Dict:
    import multiprocessing as mp
    import time

    t0 = time.time()
    rows = candidate_rows(limit)
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        results = sorted(pool.imap_unordered(_work, rows, chunksize=8), key=lambda r: r["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {**summarize(results), "out": str(out), "secs": round(time.time() - t0, 1)}


def summarize(results: List[Dict]) -> Dict:
    from collections import Counter

    fitted = [r for r in results if "units" in r]
    units = [u for r in fitted for u in r["units"]]
    good = [u for u in units if u["unit_ok"]]
    skips = Counter(r["skip"] for r in results if "skip" in r)
    errs = Counter(r["err"] for r in results if r.get("err"))
    return {"lines": len(results), "fitted": len(fitted), "lines_ok": sum(r["ok"] for r in fitted),
            "units": len(units), "units_ok": len(good), "units_censored": sum(u["censored"] for u in units),
            "symbols_covered": len({u["sym"] for u in good if u["sym"] != "_struct"}),
            "skipped": dict(skips), "top_render_errors": dict(errs.most_common(5))}


# ------------------------------------------------------------------ QA
def qa_sheet(fits: Path = OUT_DIR / "fits.jsonl", n: int = 12, out: Optional[Path] = None, seed: int = 0) -> Path:
    """Overlay: real ink (grey), unit_ok real_box (colour), rejected units (thin red)."""
    from PIL import Image, ImageDraw

    recs = [r for r in map(json.loads, open(fits, encoding="utf-8")) if "units" in r]
    pick = random.Random(seed).sample(recs, min(n, len(recs)))
    seqs = np.load(N.SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)
    Wd, Hd = 900, 120
    sheet = Image.new("RGB", (Wd, Hd * len(pick)), "white")
    d = ImageDraw.Draw(sheet)
    cols = [(30, 120, 220), (20, 160, 60), (200, 120, 0), (150, 40, 200)]
    for j, r in enumerate(pick):
        polys = N.seq6d_polys(seqs[r["id"]], r["scale_y"])
        pts = np.concatenate([np.asarray(p) for p in polys])
        x0, y0 = pts.min(0)
        s = min((Hd - 24) / max(r["h"], 1e-3), (Wd - 20) / max(pts[:, 0].max() - x0, 1e-3))
        oy = j * Hd + 18

        def T(x, y):
            return ((x - x0) * s + 10, (y - y0) * s + oy)

        for p in polys:
            d.line([T(x, y) for x, y in p], fill=(160, 160, 160), width=2)
        n_ok = 0
        for k, u in enumerate(r["units"]):
            b = u["real_box"] or u["fit_box"]
            if u["unit_ok"]:
                n_ok += 1
                d.rectangle([T(b[0], b[1]), T(b[2], b[3])], outline=cols[k % len(cols)], width=2)
            else:
                d.rectangle([T(b[0], b[1]), T(b[2], b[3])], outline=(230, 60, 60), width=1)
        g = r["global"]
        d.text((10, j * Hd + 2), f"units ok {n_ok}/{len(r['units'])}  s={g['s']:.2f} kx={g['kx']:.2f} ky={g['ky']:.2f}  "
                                 f"{r['label'][:80]}", fill=(0, 0, 0))
        d.line([(0, (j + 1) * Hd - 1), (Wd, (j + 1) * Hd - 1)], fill=(200, 200, 200))
    out = out or OUT_DIR / "qa.png"
    sheet.save(out)
    return out
