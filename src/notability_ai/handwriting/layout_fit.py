"""Analysis-by-synthesis layout fitting: where did the user actually put each glyph?

For each real handwritten line (data/route2_seq: OCR'd label + trajectory) the engine composes the same label;
every unit (a card glyph, or one engine-drawn construct: radical, tall delimiter, arrow, fraction bar) is then
moved and scaled until the engine ink lies on the real ink. Nothing is learned; it is a geometric fit.

Stage 1 (global): glyph scale s and unit-position scales (Sx, Sy) as independent parameters (no s/spacing ridge);
reported as s and kx = Sx/s, ky = Sy/s, so spacing differences show up as kx/ky instead of distorting glyphs.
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
import multiprocessing as mp
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from notability_ai.handwriting import naturalness as N
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense
from notability_ai.handwriting.strokes import stroke_as_segs
from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox
from notability_ai.paths import CARD, LAYOUT_FIT, ROUTE2_SEQ

OUT_DIR = LAYOUT_FIT  # derived from personal data -> gitignored
CAP = 0.25  # distance cap, in line-ink heights
LAMBDA = 0.02  # displacement prior weight (per unit)
MU = 0.05  # log-scale prior weight (per unit)
ACCEPT = 0.045  # line summary threshold: max(forward, reverse) mean residual / h
UNIT_MAX_RES = 0.06  # unit_ok: forward and reverse residual / h below this ...
UNIT_MIN_INK = 0.15  # ... with at least this much real ink (length, in h) assigned, not extreme, not inside another
K_RANGE = (0.4, 2.5)  # plausible spacing/glyph-size ratio kx; at its edge the line is a mis-fit (e.g. two rows)
KY_RANGE = (0.25, 2.5)  # ky is weakly identified on single-level lines (text): bounded, but its edge rejects nothing
LINE_MAX_RES = 0.1  # units in lines with max(fwd, rev) above this are never unit_ok
UNIT_MIN_IOU = 0.5  # padded IoU between the user's ink box and the fitted glyph box (shape agreement)
IOU_PAD = 0.05  # box padding (in h) so thin glyphs (-, 1, bars) are not penalised
REACH = 0.7  # |dx|, |dy| (in h) or |log scale| at/above this = extreme move (usually a mis-assignment)
STROKE_MIN_OWNED = 0.3  # whole-stroke assignment only if this share of the stroke is within the cap of some unit
WHOLE_STROKE = 0.6  # a real stroke goes wholly to the unit owning this share of its points; else it is split
DENSE_PT = 0.5  # resampling step for distance computations (pt)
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


def engine_units(strokes: list[dict]) -> list[tuple[str, int | None, np.ndarray, str, bool]]:
    """Tagged strokes grouped by gid (card glyphs and tagged constructs); any untagged stroke is its own '_struct'.
    Each unit carries its structural level path `lvl` (tex_box_engine._role)."""

    units: list[tuple[str, int | None, list[np.ndarray], str]] = []
    spb: set = set()  # units preceded by an explicit math space (\quad)
    for st in strokes:
        arr = sample_bezier_stroke_dense(stroke_as_segs(st), step_pt=DENSE_PT)[:, :2].astype(np.float64)
        if len(arr) < 2:
            continue
        gid, sym = st.get("gid"), st.get("sym")
        if gid is not None and units and units[-1][1] == gid:
            units[-1][2].append(arr)
        else:
            units.append((sym if gid is not None else "_struct", gid, [arr], st.get("lvl", "")))
        if st.get("spb"):
            spb.add(len(units) - 1)
    return [(s, g, np.concatenate(a), lv, i in spb) for i, (s, g, a, lv) in enumerate(units)]


def _capped(tree: cKDTree, q: np.ndarray, cap: float) -> np.ndarray:
    d, _ = tree.query(q, distance_upper_bound=cap)
    return np.minimum(d, cap)


# ------------------------------------------------------------------ stage 2: per-unit fit
class _Fit:
    def __init__(self, real_pts: np.ndarray, units: list[np.ndarray], h: float):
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

    def _term(self, pts: np.ndarray, rev_cell: np.ndarray, p) -> float:
        """Unit objective: forward mean + reverse mean over its ownership cell (fixed within a search stage, so
        moving onto a neighbour's ink earns nothing; a unit with an empty cell is judged by its forward term)."""
        fwd = _capped(self.rtree, pts, self.cap).mean()
        rv = rev_cell.mean() if len(rev_cell) else 0.0
        return (fwd + rv) / self.h + LAMBDA * (p[0] ** 2 + p[1] ** 2) / self.h**2 + MU * p[2] ** 2

    def owners(self) -> tuple[np.ndarray, np.ndarray]:
        """Nearest unit per real point (ties -> lower index) and whether it is within the cap."""
        own = np.argmin(self.dr, axis=0)
        return own, self.dr[own, np.arange(len(self.R))] < self.cap

    def refine(self, passes: int = 6) -> None:
        for st_xy, st_s in STEPS:
            own, ok = self.owners()
            cells = [np.flatnonzero(ok & (own == i)) for i in range(len(self.base))]
            for _ in range(passes):
                improved = False
                for i, cell in enumerate(cells):
                    cur = self._term(self.pts[i], self.dr[i, cell], self.p[i])
                    best = None
                    for k, delta in ((0, st_xy * self.h), (1, st_xy * self.h), (2, st_s)):
                        for sgn in (-1.0, 1.0):
                            q = self.p[i].copy()
                            q[k] += sgn * delta
                            pts = self._xf(i, q)
                            rev = self._rev(pts)
                            t = self._term(pts, rev[cell], q)
                            if t < cur - 1e-6 and (best is None or t < best[0]):
                                best = (t, q, pts, rev)
                    if best is not None:
                        _, self.p[i], self.pts[i], self.dr[i] = best
                        improved = True
                if not improved:
                    break


# ------------------------------------------------------------------ stage 1: global fit
def _global_transform(units: list[np.ndarray], g: np.ndarray) -> list[np.ndarray]:
    """g = (log s, log Sx, log Sy, tx, ty): glyphs scaled by s about their centres; centres placed at c*(Sx, Sy) + t.
    Glyph size and spacing are independent parameters (kx = Sx/s, ky = Sy/s is the spacing relative to glyph size)."""
    s, sx, sy = np.exp(g[:3])
    out = []
    for u in units:
        c = u.mean(0)
        c2 = c * np.array([sx, sy]) + g[3:]
        out.append(c2 + (u - c) * s)
    return out


DIRS = [np.eye(5)[k] for k in range(5)] + [np.array([1.0, 1, 1, 0, 0])]  # + uniform zoom


def _global_align(real_pts: np.ndarray, units: list[np.ndarray], h: float) -> np.ndarray:
    allp = np.concatenate(units)
    r0, r1 = real_pts.min(0), real_pts.max(0)
    e0, e1 = allp.min(0), allp.max(0)
    s = (r1[1] - r0[1]) / max(e1[1] - e0[1], 1e-3)
    sx = (r1[0] - r0[0]) / max(e1[0] - e0[0], 1e-3)
    sx = s * np.clip(sx / s, K_RANGE[0] * 1.1, K_RANGE[1] / 1.1)
    g = np.array([np.log(s), np.log(sx), np.log(s), 0.0, 0.0])
    t0 = np.concatenate(_global_transform(units, g)).min(0)
    g[3:] = r0 - t0
    rtree = cKDTree(real_pts)
    cap = CAP * h

    lo, hi = np.log(K_RANGE[0]), np.log(K_RANGE[1])
    ylo, yhi = np.log(KY_RANGE[0]), np.log(KY_RANGE[1])

    def cost(q):
        if not (lo <= q[1] - q[0] <= hi and ylo <= q[2] - q[0] <= yhi):
            return np.inf
        pts = np.concatenate(_global_transform(units, q))
        return _capped(rtree, pts, cap).mean() + _capped(cKDTree(pts), real_pts, cap).mean()

    c = cost(g)
    for st_s, st_t in ((0.2, 0.2 * h), (0.08, 0.08 * h), (0.03, 0.03 * h)):
        for _ in range(15):
            best = None
            for v in DIRS:
                for sgn in (-1.0, 1.0):
                    q = g + sgn * v * np.array([st_s, st_s, st_s, st_t, st_t])
                    cq = cost(q)
                    if cq < c - 1e-9 and (best is None or cq < best[0]):
                        best = (cq, q)
            if best is None:
                break
            c, g = best
    return g


def fit_line(real_polys: list[np.ndarray], strokes: list[dict], keep_pts: bool = False) -> dict | None:
    units = engine_units(strokes)
    if not units:
        return None
    dens = [_densify(np.asarray(p, dtype=np.float64), DENSE_PT) for p in real_polys]
    R = np.concatenate(dens)
    sid = np.concatenate([np.full(len(d), k) for k, d in enumerate(dens)])
    h = float(R[:, 1].max() - R[:, 1].min())
    raw = [u[2] for u in units]
    g = _global_align(R, raw, h)
    fit = _Fit(R, _global_transform(raw, g), h)
    fit.refine()
    own1, ok1 = fit.owners()
    orphan = np.bincount(own1[ok1], minlength=len(units)) == 0  # no real ink nearest even after refinement

    owner, owned = fit.owners()
    owner, owned, split_with = _stroke_assign(owner, owned, sid, len(units))
    fwd_all = np.concatenate([_capped(fit.rtree, p, fit.cap) for p in fit.pts])
    fwd = float(fwd_all.mean() / h)
    rev = float(fit.dr.min(0).mean() / h)
    out_units = []
    for i, ((sym, gid, eng, lvl, spb), pts, q) in enumerate(zip(units, fit.pts, fit.p)):
        mine = owned & (owner == i)
        fr = float(_capped(fit.rtree, pts, fit.cap).mean() / h)
        rr = float(fit.dr[i, mine].mean() / h) if mine.any() else CAP
        extreme = bool(max(abs(q[0]), abs(q[1])) / h >= REACH - 1e-9 or abs(q[2]) >= REACH - 1e-9)
        rb = R[mine]
        e0, e1 = eng.min(0), eng.max(0)
        f0, f1 = pts.min(0), pts.max(0)
        out_units.append(
            {
                "i": i,
                "sym": sym,
                "gid": gid,
                "lvl": lvl,
                "spb": bool(spb),
                "orphan": bool(orphan[i]),
                "eng_box": [round(float(v), 2) for v in (*e0, *e1)],  # engine frame (pt @ fs 13, after engine drift)
                "fit_box": [round(float(v), 2) for v in (*f0, *f1)],  # fitted engine ink, real-line pt frame
                "real_box": [round(float(v), 2) for v in (*rb.min(0), *rb.max(0))] if len(rb) else None,  # user's ink
                "ink": round(float(mine.sum() * DENSE_PT / h), 3),
                "split_with": sorted(split_with[i]),
                "d": [round(float(q[0] / h), 4), round(float(q[1] / h), 4), round(float(q[2]), 4)],
                "r": round(fr, 4),
                "rr": round(rr, 4),
                "extreme": extreme,
            }
        )
    rec = qualify(
        {
            "h": round(h, 3),
            "global": {"s": round(float(np.exp(g[0])), 4), "kx": round(float(np.exp(g[1] - g[0])), 4), "ky": round(float(np.exp(g[2] - g[0])), 4)},
            "fwd": round(fwd, 4),
            "rev": round(rev, 4),
            "units": out_units,
        }
    )
    if keep_pts:  # QA / harvest only (not serialisable): fitted engine ink per unit + the engine's own unfitted ink,
        # plus the final real-ink ownership (dense point -> unit, within cap, source stroke index) and global params
        rec["_pts"], rec["_eng"] = fit.pts, raw
        rec["_own"], rec["_owned"], rec["_sid"], rec["_g"] = owner, owned, sid, g
    return rec


def _stroke_assign(owner: np.ndarray, owned: np.ndarray, sid: np.ndarray, n_units: int):
    """Real ink goes to units by whole pen-down strokes (majority >= WHOLE_STROKE of its owned points, and at least
    STROKE_MIN_OWNED of the stroke within the cap), so touching glyphs are not cut at a Voronoi midpoint. Strokes shared
    by several units stay point-wise; `split_with[i]` lists the units that share a stroke with unit i. A stroke with a
    clear owner but too little of it within the cap also stays point-wise and is NOT flagged (joins undercounted)."""
    owner, owned = owner.copy(), owned.copy()
    split_with: list[set] = [set() for _ in range(n_units)]
    for k in np.unique(sid):
        m = sid == k
        cnt = np.bincount(owner[m & owned], minlength=n_units)
        if cnt.sum() == 0:
            continue
        top = int(cnt.argmax())
        if cnt[top] >= WHOLE_STROKE * cnt.sum():
            if cnt.sum() >= STROKE_MIN_OWNED * m.sum():
                owner[m], owned[m] = top, True
        else:
            sharers = set(np.flatnonzero(cnt).tolist())
            for i in sharers:
                split_with[i] |= sharers - {i}
    return owner, owned, split_with


NOT_CONTAINERS = set("_√()[]{}|‖")  # structs and brackets legitimately enclose/touch other glyphs


def _mark_inside(units: list[dict]) -> None:
    """Nested REAL ink: `inside` = the unit's real-ink centre lies within a larger non-bracket unit's real-ink box;
    that larger unit is flagged `contains`. Either means the two glyphs' ink could not be separated: both are
    excluded (judging only the smaller one would drop exactly the tightly written pairs and keep the swallower)."""
    for u in units:
        u["inside"] = u["contains"] = False
    for u in units:
        b = u["real_box"]
        if b is None:
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        area = (b[2] - b[0]) * (b[3] - b[1])
        for o in units:
            ob = o["real_box"]
            if o is u or ob is None or o["sym"] in NOT_CONTAINERS or o["sym"] == "_struct" or o["sym"].startswith("tall"):
                continue
            mx, my = 0.1 * (ob[2] - ob[0]), 0.1 * (ob[3] - ob[1])
            if (ob[2] - ob[0]) * (ob[3] - ob[1]) > area and ob[0] + mx < cx < ob[2] - mx and ob[1] + my < cy < ob[3] - my:
                u["inside"] = o["contains"] = True
                break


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


def qualify(rec: dict) -> dict:
    """(Re)compute line `ok` and per-unit `unit_ok` from stored fit fields (single source of the acceptance rule)."""
    g = rec["global"]  # kx, ky = spacing relative to glyph size
    k_edge = any(min(abs(np.log(g[k]) - np.log(K_RANGE[0])), abs(np.log(g[k]) - np.log(K_RANGE[1]))) < 0.05 for k in ("kx",))
    line_usable = max(rec["fwd"], rec["rev"]) <= LINE_MAX_RES and not k_edge
    rec["ok"] = bool(max(rec["fwd"], rec["rev"]) <= ACCEPT and not k_edge)
    pad = IOU_PAD * rec["h"]
    _mark_inside(rec["units"])
    for u in rec["units"]:
        u["iou"] = round(_padded_iou(u["real_box"], u["fit_box"], pad), 3)
        u["unit_ok"] = bool(
            line_usable
            and u["r"] < UNIT_MAX_RES
            and u["rr"] < UNIT_MAX_RES
            and u["ink"] >= UNIT_MIN_INK
            and not u["extreme"]
            and not u["inside"]
            and not u["contains"]
            and not u["orphan"]
            and u["iou"] >= UNIT_MIN_IOU
        )
    return rec


def requalify(fits: Path = None) -> dict:
    """Re-apply `qualify` to an existing fits.jsonl (after changing thresholds) without refitting."""
    fits = fits or OUT_DIR / "fits.jsonl"
    recs = [json.loads(l) for l in open(fits, encoding="utf-8")]
    recs = [qualify(r) if "units" in r else r for r in recs]
    tmp = fits.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    tmp.replace(fits)  # atomic
    return summarize(recs)


# ------------------------------------------------------------------ batch
_W: dict = {}


def _init_worker():

    _W["bank"] = LosslessPersonalBank(str(CARD), seed=0)
    _W["seqs"] = np.load(ROUTE2_SEQ / "trajectories_6d.npz", allow_pickle=True)


def _reset_bank(bank, key: str) -> None:
    """Make each line independent of what the worker rendered before (variant LRU + AR(1) motor state)."""
    bank.rng = random.Random(key + "b")
    bank._recent_ids = {}
    bank._motor_rot, bank._motor_shear, bank._motor_aspect, bank._motor_scale = 0.0, 0.0, 1.0, 1.0


def _work(row: dict, keep_pts: bool = False) -> dict:

    rec = {"id": row["id"], "label": row["label"], "kind": row["kind"], "scale_y": row["scale_y"]}
    bank = _W["bank"]
    _reset_bank(bank, row["id"])
    before = dict(bank.missing)
    try:
        sts, _, _ = layout_latex_line_texbox(N.engine_latex(row["label"], row["kind"]), 0.0, 0.0, bank, random.Random(row["id"]), fontsize=13.0, max_width=1e9)
    except Exception as e:
        return {**rec, "skip": f"render_error:{type(e).__name__}", "err": str(e).splitlines()[0][:80] if str(e) else ""}
    if sum(bank.missing.values()) > sum(before.values()):
        return {**rec, "skip": "missing_glyph", "missing": sorted(k for k, v in bank.missing.items() if v > before.get(k, 0))}
    polys = [np.asarray(p) for p in N.seq6d_polys(_W["seqs"][row["id"]], float(row["scale_y"]))]
    if not polys:
        return {**rec, "skip": "no_real_ink"}
    res = fit_line(polys, sts, keep_pts)
    return {**rec, **res} if res else {**rec, "skip": "no_engine_ink"}


def candidate_rows(limit: int | None = None) -> list[dict]:
    seqs = np.load(ROUTE2_SEQ / "trajectories_6d.npz", allow_pickle=True)
    keys = set(seqs.files)
    rows = []
    for ln in open(ROUTE2_SEQ / "lines_labeled.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if N._select(r, keys):
            rows.append({"id": r["id"], "label": r["label"].strip(), "kind": r["kind"], "scale_y": float(r["norm"]["scale_y"])})
    random.Random(0).shuffle(rows)
    return rows[:limit] if limit else rows


def run(limit: int | None = None, workers: int = 8, out: Path = OUT_DIR / "fits.jsonl") -> dict:

    t0 = time.time()
    rows = candidate_rows(limit)
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        results = sorted(pool.imap_unordered(_work, rows, chunksize=8), key=lambda r: r["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {**summarize(results), "out": str(out), "secs": round(time.time() - t0, 1)}


def summarize(results: list[dict]) -> dict:

    fitted = [r for r in results if "units" in r]
    units = [u for r in fitted for u in r["units"]]
    good = [u for u in units if u["unit_ok"]]
    skips = Counter(r["skip"] for r in results if "skip" in r)
    errs = Counter(r["err"] for r in results if r.get("err"))
    return {
        "lines": len(results),
        "fitted": len(fitted),
        "lines_ok": sum(r["ok"] for r in fitted),
        "units": len(units),
        "units_ok": len(good),
        "units_extreme": sum(u["extreme"] for u in units),
        "units_inside": sum(u["inside"] for u in units),
        "units_split": sum(bool(u["split_with"]) for u in units),
        "units_contains": sum(u["contains"] for u in units),
        "units_orphan": sum(u["orphan"] for u in units),
        "symbols_covered": len({u["sym"] for u in good if u["sym"] != "_struct"}),
        "skipped": dict(skips),
        "top_render_errors": dict(errs.most_common(5)),
    }


# ------------------------------------------------------------------ QA
STATUS_COL = {"ok": (20, 150, 60), "inside": (235, 140, 0), "extreme": (150, 40, 200), "reject": (220, 40, 40)}


def _status(u: dict) -> str:
    if u["unit_ok"]:
        return "ok"
    return "inside" if (u["inside"] or u["contains"]) else "extreme" if u["extreme"] else "reject"


def qa_sheet(fits: Path = OUT_DIR / "fits.jsonl", n: int = 8, out: Path | None = None, seed: int = 0, ids: list[str] | None = None) -> Path:
    """Per line, three rows on one scale: (1) the user's real ink, (2) the engine's own layout of the same label,
    (3) real ink (grey) with the FITTED engine glyphs on top, coloured by verdict
    (green ok / orange inside another glyph / purple extreme move / red rejected) and script levels annotated.
    Lines are re-fitted here (deterministic), so what is drawn is exactly what was measured."""

    recs = {r["id"]: r for r in map(json.loads, open(fits, encoding="utf-8")) if "units" in r}
    pick = ids or random.Random(seed).sample(sorted(recs), min(n, len(recs)))
    _init_worker()
    seqs = _W["seqs"]
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 15)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 11)
    except OSError:
        font = small = ImageFont.load_default()
    Wd, RH, PAD = 1500, 120, 14
    panels = []
    for rid in pick:
        r0 = recs[rid]
        r = _work({k: r0[k] for k in ("id", "label", "kind", "scale_y")}, keep_pts=True)
        if "units" not in r:
            continue
        polys = [np.asarray(p) for p in N.seq6d_polys(seqs[rid], r["scale_y"])]
        R_ = np.concatenate(polys)
        x0, y0 = R_.min(0)
        x1, y1 = R_.max(0)
        eng = r["_eng"]
        E = np.concatenate(eng)
        es = (y1 - y0) / max(np.ptp(E[:, 1]), 1e-3)  # engine row: same ink height as the real line
        s = min((RH - 2 * PAD) / max(y1 - y0, 1e-3), (Wd - 2 * PAD) / max(x1 - x0, np.ptp(E[:, 0]) * es, 1e-3))
        img = Image.new("RGB", (Wd, 3 * RH + 30), "white")
        d = ImageDraw.Draw(img)
        n_ok = sum(u["unit_ok"] for u in r["units"])
        g = r["global"]
        d.text((PAD, 4), f"{r['label'][:110]}", fill=(0, 0, 0), font=font)
        d.text((Wd - 520, 6), f"{rid}   ok {n_ok}/{len(r['units'])}   s={g['s']:.2f}  kx={g['kx']:.2f}  ky={g['ky']:.2f}", fill=(90, 90, 90), font=small)

        def T(x, y, row, ox=x0, oy=y0, sc=s):
            return ((x - ox) * sc + PAD, (y - oy) * sc + 30 + row * RH + PAD)

        for k, lab in enumerate(("user (real)", "engine (as rendered)", "fit: engine glyphs on user ink")):
            d.text((Wd - 220, 30 + k * RH + 2), lab, fill=(150, 150, 150), font=small)
            d.line([(0, 30 + k * RH), (Wd, 30 + k * RH)], fill=(225, 225, 225))
        for p in polys:  # row 0: real ink
            d.line([T(x, y, 0) for x, y in p], fill=(0, 0, 0), width=2)
        ex0, ey0 = E.min(0)
        for u in eng:  # row 1: engine ink (dense points)
            for x, y in u[::2]:
                cx, cy = T(x, y, 1, ex0, ey0, s * es)
                d.ellipse([cx - 1.1, cy - 1.1, cx + 1.1, cy + 1.1], fill=(30, 90, 200))
        for p in polys:  # row 2: overlay
            d.line([T(x, y, 2) for x, y in p], fill=(200, 200, 200), width=5)
        for u, pts in zip(r["units"], r["_pts"]):
            col = STATUS_COL[_status(u)]
            for x, y in pts[::2]:
                cx, cy = T(x, y, 2)
                d.ellipse([cx - 1.4, cy - 1.4, cx + 1.4, cy + 1.4], fill=col)
            if u["lvl"].replace("t", ""):
                b = u["fit_box"]
                d.text(T(b[0], b[1] - 0.12 * r["h"], 2), u["lvl"].replace("t", ""), fill=(120, 120, 120), font=small)
        panels.append(img)
    legend = Image.new("RGB", (Wd, 28), "white")
    dl = ImageDraw.Draw(legend)
    xx = PAD
    for name, col in (
        ("ok (used for stats)", "ok"),
        ("nested ink (inside / contains)", "inside"),
        ("extreme move", "extreme"),
        ("rejected (residual / IoU / line)", "reject"),
    ):
        dl.rectangle([xx, 8, xx + 14, 22], fill=STATUS_COL[col])
        dl.text((xx + 20, 6), name, fill=(0, 0, 0), font=font)
        xx += 300
    sheet = Image.new("RGB", (Wd, 28 + sum(p.height for p in panels)), "white")
    sheet.paste(legend, (0, 0))
    y = 28
    for p in panels:
        sheet.paste(p, (0, y))
        y += p.height
    out = out or OUT_DIR / "qa.png"
    sheet.save(out)
    return out
