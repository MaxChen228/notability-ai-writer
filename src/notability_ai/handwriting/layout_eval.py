"""P2c evaluation: does the engine WITH the layout bank place glyphs like the user, on lines the bank never saw?

The bank is built from training notes only (layout_stats._split groups held-out lines by source note). Each
held-out fitted line is re-rendered exactly as layout_fit rendered it (same bank reset, same rng) with and without
the layout bank; the new engine boxes replace `eng_box` in the stored fit and the SAME measurement code
(layout_stats.samples_from_line) gives engine values to compare with the user's real values.

Per quantity, class level (ctx[1]):  n-weighted |median(user) - median(engine)|  before vs after, and the
spread ratio IQR(engine) / IQR(user) (does the engine vary as much as the user?).
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from notability_ai.handwriting import layout_fit as F
from notability_ai.handwriting import layout_stats as S
from notability_ai.handwriting import naturalness as N
from notability_ai.handwriting.layout_apply import Line
from notability_ai.handwriting.strokes import stroke_pts
from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox
from notability_ai.paths import OUTPUTS

log = logging.getLogger(__name__)
OUT = OUTPUTS / "layout_qa"


def _render(row: dict, layout) -> list[dict] | None:
    bank = F._W["bank"]
    F._reset_bank(bank, row["id"])
    try:
        sts, _, _ = layout_latex_line_texbox(
            N.engine_latex(row["label"], row["kind"]), 0.0, 0.0, bank, random.Random(row["id"]), fontsize=13.0, max_width=1e9, layout=layout
        )
    except Exception:
        log.warning("render failed for id=%s", row["id"], exc_info=True)
        return None
    return sts


def _units(sts: list[dict]) -> list[dict]:
    return Line(sts).units


def evaluate(limit: int | None = None, variability: float = 0.0, sheet_out: Path | None = None) -> dict:
    """Held-out before/after: bias of the group medians and spread (IQR) relative to the user's, per quantity."""
    recs = [r for r in map(json.loads, open(S.FITS, encoding="utf-8")) if "units" in r]
    train = S.LayoutBank.build([r for r in recs if not S._split(r["id"])])
    train.variability = variability
    test = [r for r in recs if S._split(r["id"])][:limit]
    F._init_worker()
    flat = set(train.data["_meta"]["flat"])
    pairs = []  # (rec with old engine boxes, rec with new engine boxes)
    mism = 0
    for r in test:
        sts = _render(r, train)
        if sts is None:
            continue
        nu = _units(sts)
        if [u["sym"] for u in nu] != [u["sym"] for u in r["units"]]:
            mism += 1
            continue
        r2 = {**r, "units": [{**u, "eng_box": n["eng_box"]} for u, n in zip(r["units"], nu)]}
        pairs.append((r, r2))
    res = {"lines": len(pairs), "unit_mismatch": mism, "quantities": {}}
    for q in ("size", "gap", "script_dx", "script_dy", "script_size"):
        groups: dict[str, dict[str, list[float]]] = {}
        for old, new in pairs:
            for tag, rec in (("old", old), ("new", new)):
                for ctx, rv, ev in S.samples_from_line(rec, flat).get(q, []):
                    g = groups.setdefault(ctx[1], {"user_old": [], "user_new": [], "old": [], "new": []})
                    g[tag].append(ev)
                    g["user_" + tag].append(rv)
        bo = bn = tot = 0.0
        sp = []
        for g in groups.values():
            n = min(len(g["old"]), len(g["new"]))
            if n < 20:
                continue
            u = np.asarray(g["user_old"])
            mu = np.median(u)
            bo += n * abs(mu - np.median(g["old"]))
            bn += n * abs(mu - np.median(g["new"]))
            tot += n
            iq = lambda a: np.subtract(*np.percentile(a, [75, 25]))
            if iq(u) > 0:
                sp.append((iq(g["old"]) / iq(u), iq(g["new"]) / iq(u)))
        if tot:
            res["quantities"][q] = {
                "n": int(tot),
                "bias_before": round(bo / tot, 3),
                "bias_after": round(bn / tot, 3),
                "iqr_ratio_before": round(float(np.median([a for a, _ in sp])), 2) if sp else None,
                "iqr_ratio_after": round(float(np.median([b for _, b in sp])), 2) if sp else None,
            }
    res["variability"] = variability
    res["sheet"] = str(sheet([p[0] for p in pairs], train, out=sheet_out or OUT / "p2c_before_after.png"))
    return res


def sweep(alphas=(0.0, 0.35, 0.6, 1.0), limit: int | None = None) -> dict:
    """Tune layout variability: for each alpha, bias (should not grow) and IQR ratio (towards the user's spread,
    which itself includes fit noise, so the target is below 1). One before/after sheet per alpha."""
    return {str(a): evaluate(limit, a, OUT / f"p2c_variability_{a:.2f}.png") for a in alphas}


def sheet(recs: list[dict], layout, n: int = 8, seed: int = 0, out: Path = OUT / "p2c_before_after.png") -> Path:
    """Per held-out line, three rows on one ink-height scale: user (black), engine before (blue), engine with the
    user's layout bank (green)."""

    pick = random.Random(seed).sample(recs, min(n, len(recs)))
    seqs = F._W["seqs"]
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 15)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 12)
    Wd, RH, PAD = 1500, 110, 14
    imgs = []
    for r in pick:
        real = [np.asarray(p) for p in N.seq6d_polys(seqs[r["id"]], r["scale_y"])]
        rows = [("you", real, (0, 0, 0))]
        for lab, lay, col in (("engine (before)", None, (30, 90, 200)), ("engine + your layout bank", layout, (20, 140, 60))):
            sts = _render(r, lay)
            rows.append((lab, [stroke_pts(st) for st in sts], col))
        H = r["h"]
        img = Image.new("RGB", (Wd, 26 + 3 * RH), "white")
        d = ImageDraw.Draw(img)
        d.text((PAD, 4), r["label"][:120], fill=(90, 90, 90), font=font)
        for k, (lab, polys, col) in enumerate(rows):
            P = np.vstack([p for p in polys if len(p)])
            x0, y0 = P.min(0)
            s = (RH - 2 * PAD) / max(np.ptp(P[:, 1]), 1e-3) if k else (RH - 2 * PAD) / max(H, 1e-3)
            s = min(s, (Wd - 2 * PAD - 200) / max(np.ptp(P[:, 0]), 1e-3))
            oy = 26 + k * RH + PAD
            for p in polys:
                if len(p) > 1:
                    d.line([((x - x0) * s + PAD, (y - y0) * s + oy) for x, y in p], fill=col, width=2)
            d.text((Wd - 200, 26 + k * RH + 4), lab, fill=(150, 150, 150), font=small)
            d.line([(0, 26 + k * RH), (Wd, 26 + k * RH)], fill=(230, 230, 230))
        imgs.append(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    full = Image.new("RGB", (Wd, sum(i.height for i in imgs)), "white")
    y = 0
    for i in imgs:
        full.paste(i, (0, y))
        y += i.height
    full.save(out)
    return out
