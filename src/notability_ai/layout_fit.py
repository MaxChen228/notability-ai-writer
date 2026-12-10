"""Analysis-by-synthesis layout fitting: where did the user actually put each glyph?

For each real handwritten line (data/route2_seq: OCR'd label + trajectory) the engine composes the same label,
then every glyph unit (a card glyph, or a run of engine-drawn structure strokes such as a fraction bar or radical)
is moved and scaled until the engine ink lies on the real ink. Nothing is learned; it is a geometric fit:

  cost = mean_{engine pts} min(d(p, real ink), cap) + mean_{real pts} min(d(q, engine ink), cap)
         + LAMBDA * sum_units (dx^2 + dy^2) / h^2 + MU * sum_units ls^2

stage 1 fits one global (log sx, log sy, tx, ty); stage 2 does coarse-to-fine pattern search per unit
over (dx, dy, log scale). The fitted unit boxes are the user's real glyph placements, which downstream code
turns into context-conditional layout statistics. Lines whose residual stays high (OCR error, mis-segmented
line, different glyph shapes) are marked rejected rather than trusted.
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
CAP = 0.25          # distance cap, in line-ink heights
LAMBDA = 0.02       # displacement prior weight
MU = 0.05           # log-scale prior weight
ACCEPT = 0.045      # max(forward, reverse) mean residual, in line-ink heights
DENSE_PT = 0.5      # resampling step for distance computations (pt)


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
    """Group engine strokes into units: tagged card glyphs by gid; every engine-drawn (untagged) stroke is its own '_struct'."""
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


# ------------------------------------------------------------------ fitter
class _Fit:
    def __init__(self, real_pts: np.ndarray, units: List[np.ndarray], h: float):
        self.R = real_pts
        self.rtree = cKDTree(real_pts)
        self.h = h
        self.cap = CAP * h
        self.base = [u.copy() for u in units]           # unit points after global transform
        self.cent = [u.mean(0) for u in units]
        self.p = np.zeros((len(units), 3))              # dx, dy, log scale per unit
        self.n_eng = sum(len(u) for u in units)
        self.pts = [u.copy() for u in units]
        self.fwd = np.array([self._fwd(u) for u in self.pts])     # summed capped forward distance per unit
        self.dr = np.stack([self._rev(u) for u in self.pts])      # (units, R) distance of real pts to each unit

    def _xf(self, i: int, p) -> np.ndarray:
        return self.cent[i] + (self.base[i] - self.cent[i]) * np.exp(p[2]) + p[:2]

    def _fwd(self, pts: np.ndarray) -> float:
        d, _ = self.rtree.query(pts, distance_upper_bound=self.cap)
        return float(np.minimum(d, self.cap).sum())

    def _rev(self, pts: np.ndarray) -> np.ndarray:
        d, _ = cKDTree(pts).query(self.R, distance_upper_bound=self.cap)
        return np.minimum(d, self.cap)

    def _prior(self, p) -> float:
        return LAMBDA * (p[0] ** 2 + p[1] ** 2) / self.h ** 2 + MU * p[2] ** 2

    def cost(self) -> float:
        return (self.fwd.sum() / self.n_eng + self.dr.min(0).mean()) / self.h + sum(self._prior(q) for q in self.p)

    def residuals(self) -> Tuple[float, float]:
        return float(self.fwd.sum() / self.n_eng / self.h), float(self.dr.min(0).mean() / self.h)

    def refine(self, steps=((0.15, 0.15), (0.07, 0.07), (0.03, 0.03)), passes: int = 3) -> None:
        n = len(self.base)
        for st_xy, st_s in steps:
            for _ in range(passes):
                improved = False
                for i in range(n):
                    others = np.delete(self.dr, i, axis=0).min(0) if n > 1 else np.full(len(self.R), self.cap)
                    cur_term = (self.fwd[i] / self.n_eng + np.minimum(others, self.dr[i]).mean()) / self.h + self._prior(self.p[i])
                    best = None
                    for k, delta in ((0, st_xy * self.h), (1, st_xy * self.h), (2, st_s)):
                        for sgn in (-1.0, 1.0):
                            q = self.p[i].copy()
                            q[k] += sgn * delta
                            pts = self._xf(i, q)
                            f = self._fwd(pts)
                            r = self._rev(pts)
                            term = (f / self.n_eng + np.minimum(others, r).mean()) / self.h + self._prior(q)
                            if term < cur_term - 1e-6 and (best is None or term < best[0]):
                                best = (term, q, pts, f, r)
                    if best is not None:
                        _, self.p[i], self.pts[i], self.fwd[i], self.dr[i] = best
                        improved = True
                if not improved:
                    break


def _global_align(real_pts: np.ndarray, eng_pts: np.ndarray, h: float) -> np.ndarray:
    """Similarity-ish fit (log sx, log sy, tx, ty) of the whole engine line onto the real line -> 2x3 affine."""
    r0, r1 = real_pts.min(0), real_pts.max(0)
    e0, e1 = eng_pts.min(0), eng_pts.max(0)
    s = (r1[1] - r0[1]) / max(e1[1] - e0[1], 1e-3)
    p = np.array([np.log(s), np.log(s), r0[0] - e0[0] * s, r0[1] - e0[1] * s])
    rtree = cKDTree(real_pts)
    cap = CAP * h

    def cost(q):
        pts = eng_pts * np.exp(q[:2]) + q[2:]
        d1, _ = rtree.query(pts, distance_upper_bound=cap)
        d2, _ = cKDTree(pts).query(real_pts, distance_upper_bound=cap)
        return np.minimum(d1, cap).mean() + np.minimum(d2, cap).mean()

    c = cost(p)
    for st_s, st_t in ((0.2, 0.2 * h), (0.08, 0.08 * h), (0.03, 0.03 * h)):
        for _ in range(12):
            best = None
            for k, d in ((0, st_s), (1, st_s), (2, st_t), (3, st_t)):
                for sgn in (-1.0, 1.0):
                    q = p.copy()
                    q[k] += sgn * d
                    cq = cost(q)
                    if cq < c - 1e-9 and (best is None or cq < best[0]):
                        best = (cq, q)
            if best is None:
                break
            c, p = best
    return np.array([[np.exp(p[0]), 0.0, p[2]], [0.0, np.exp(p[1]), p[3]]])


def fit_line(real_polys: List[np.ndarray], strokes: List[dict]) -> Optional[Dict]:
    units = engine_units(strokes)
    if not units:
        return None
    R = np.concatenate([_densify(np.asarray(p, dtype=np.float64), DENSE_PT) for p in real_polys])
    h = float(R[:, 1].max() - R[:, 1].min())
    allp = np.concatenate([u[2] for u in units])
    A = _global_align(R, allp, h)
    base = [u[2] @ A[:, :2].T + A[:, 2] for u in units]
    fit = _Fit(R, base, h)
    fit.refine()
    fwd, rev = fit.residuals()
    out_units = []
    for (sym, gid, eng), pts, q in zip(units, fit.pts, fit.p):
        e0, e1 = eng.min(0), eng.max(0)
        f0, f1 = pts.min(0), pts.max(0)
        ur = float(fit.rtree.query(pts, distance_upper_bound=fit.cap)[0].clip(max=fit.cap).mean() / h)
        out_units.append({"sym": sym, "gid": gid,
                          "eng_box": [round(float(v), 2) for v in (*e0, *e1)],   # engine units (pt @ fs 13)
                          "fit_box": [round(float(v), 2) for v in (*f0, *f1)],   # real-line pt coordinates
                          "d": [round(float(q[0] / h), 4), round(float(q[1] / h), 4), round(float(q[2]), 4)],
                          "r": round(ur, 4)})                                    # unit forward residual / h
    return {"h": round(h, 3), "global": [round(float(v), 4) for v in A.ravel()],
            "fwd": round(fwd, 4), "rev": round(rev, 4), "ok": bool(max(fwd, rev) <= ACCEPT), "units": out_units}


# ------------------------------------------------------------------ batch
_W: dict = {}


def _init_worker():
    from .route1_bank import LosslessPersonalBank

    _W["bank"] = LosslessPersonalBank(str(ROOT / "data" / "penmark_card" / "personal_card.json"), seed=0)
    _W["seqs"] = np.load(N.SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)


def _work(row: dict) -> dict:
    from .tex_box_engine import layout_latex_line_texbox

    rec = {"id": row["id"], "label": row["label"], "kind": row["kind"]}
    bank = _W["bank"]
    rng = random.Random(row["id"])
    bank.rng = random.Random(row["id"] + "b")
    before = sum(bank.missing.values())
    try:
        sts, _, _ = layout_latex_line_texbox(N.engine_latex(row["label"], row["kind"]), 0.0, 0.0, bank, rng,
                                             fontsize=13.0, max_width=1e9)
    except Exception as e:
        return {**rec, "skip": f"render_error:{type(e).__name__}"}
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
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool, open(out, "w", encoding="utf-8") as f:
        for r in pool.imap_unordered(_work, rows, chunksize=8):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            results.append(r)
    fitted = [r for r in results if "units" in r]
    ok = [r for r in fitted if r["ok"]]
    skips: Dict[str, int] = {}
    for r in results:
        if "skip" in r:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    syms = {u["sym"] for r in ok for u in r["units"] if u["sym"] != "_struct"}
    return {"lines": len(rows), "fitted": len(fitted), "accepted": len(ok), "skipped": skips,
            "median_residual": round(float(np.median([max(r["fwd"], r["rev"]) for r in fitted])), 4) if fitted else None,
            "glyph_units": sum(len(r["units"]) for r in ok), "symbols_covered": len(syms),
            "out": str(out), "secs": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ QA
def qa_sheet(fits: Path = OUT_DIR / "fits.jsonl", n: int = 12, out: Optional[Path] = None, seed: int = 0) -> Path:
    """Overlay: real ink (grey) + fitted unit boxes (colour) for a random sample, accepted and rejected."""
    from PIL import Image, ImageDraw

    recs = [json.loads(l) for l in open(fits, encoding="utf-8")]
    recs = [r for r in recs if "units" in r]
    rnd = random.Random(seed)
    acc = [r for r in recs if r["ok"]]
    rej = [r for r in recs if not r["ok"]]
    pick = rnd.sample(acc, min(len(acc), n * 2 // 3)) + rnd.sample(rej, min(len(rej), n - n * 2 // 3))
    seqs = np.load(N.SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)
    scale_y = {r["id"]: r["scale_y"] for r in candidate_rows()}
    Wd, Hd = 900, 120
    sheet = Image.new("RGB", (Wd, Hd * len(pick)), "white")
    d = ImageDraw.Draw(sheet)
    cols = [(220, 40, 40), (30, 120, 220), (20, 160, 60), (200, 120, 0), (150, 40, 200)]
    for j, r in enumerate(pick):
        polys = N.seq6d_polys(seqs[r["id"]], scale_y[r["id"]])
        pts = np.concatenate([np.asarray(p) for p in polys])
        x0, y0 = pts.min(0)
        s = min((Hd - 24) / max(r["h"], 1e-3), (Wd - 20) / max(pts[:, 0].max() - x0, 1e-3))
        oy = j * Hd + 18

        def T(x, y):
            return ((x - x0) * s + 10, (y - y0) * s + oy)

        for p in polys:
            d.line([T(x, y) for x, y in p], fill=(150, 150, 150), width=2)
        for k, u in enumerate(r["units"]):
            b = u["fit_box"]
            d.rectangle([T(b[0], b[1]), T(b[2], b[3])], outline=cols[k % len(cols)], width=1)
        d.text((10, j * Hd + 2), f"{'OK ' if r['ok'] else 'REJ'} fwd={r['fwd']:.3f} rev={r['rev']:.3f}  {r['label'][:90]}",
               fill=(0, 0, 0) if r["ok"] else (200, 0, 0))
        d.line([(0, (j + 1) * Hd - 1), (Wd, (j + 1) * Hd - 1)], fill=(200, 200, 200))
    out = out or OUT_DIR / "qa.png"
    sheet.save(out)
    return out
