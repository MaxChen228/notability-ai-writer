"""Wild in-context glyph bank: the user's own fast, in-line glyphs harvested from real notes (Route 1 extra variants).

The card (personal_card.json) holds slow, careful template glyphs; real notes are written fast. This module cuts
the user's real glyphs out of real lines and stores them as extra card-format variants, so the bank can write
with in-context ink (knob `p_wild`, OFF by default).

Harvest (build time, `python -m notability_ai.handwriting.wild_bank build`):
  1. Only lines of `harvest`-split notes (naturalness.note_split); opt/audit notes never contribute ink.
  2. Each line is re-fitted with layout_fit (deterministic, same as fits.jsonl) to get the final real-ink ownership.
     A base-level card glyph unit is kept only if it is `unit_ok`, shares no pen stroke with another unit, its ink
     is a set of WHOLE pen strokes (natural start/end points) covering >= COVER of its owned ink, and the box of
     that ink agrees with the fitted engine glyph (padded IoU >= MIN_IOU); no stroke may lie beside the rest of the
     glyph (`strokes_cohere`: a swallowed neighbour such as the ')' after an x).
  3. Points stay exactly as written (2 pt arc-length samples + pressure); they are scaled into card units with the
     line's fitted glyph scale and joined by an interpolating Catmull-Rom cubic Bezier (passes through every point).
  4. Fidelity filter: a glyph classifier (card variants + wild instances, cross-fitted by note so an instance is
     never judged by a model that saw it) must agree with the label; confusable sets need a higher probability.
     `refilter` re-applies (tightened) thresholds to a built card without re-harvesting.
Runtime: route1_bank.LosslessPersonalBank._pick_wild (knobs p_wild, wild_min, wild_top, wild_card).
Output: data/penmark_card/wild_card.json, same variant schema as personal_card.json plus provenance
(line_id, note, pos B/M/E, left/right neighbours, fit residuals, classifier probability).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from notability_ai.paths import CARD, PENMARK, ROUTE2_SEQ, WILD_CARD

log = logging.getLogger(__name__)

ENGINE_FS = 13.0  # layout_fit renders at this font size
ENGINE_XH_PT = ENGINE_FS * 0.56  # x-height the bank targets at that size (route1_bank._render_variant x_h_target)
MIN_IOU = 0.6  # padded IoU between the harvested whole-stroke ink box and the fitted engine glyph box
COVER = 0.9  # whole strokes must carry this share of the unit's owned dense points
MAX_RES = 0.05  # forward/reverse fit residual (/ line height); layout_fit's unit_ok allows 0.06
P_ACCEPT = 0.7  # classifier probability of the label needed to keep an instance ...
P_ACCEPT_CONFUSABLE = 0.85  # ... and for labels in a confusable set
CONFUSABLE = [
    set("1l|I/"),
    set("0oOθ"),
    {"x", "×", "X", "χ", "+"},
    set("cC("),
    set("sS5"),
    {"v", "V", "ν", "u", "U"},
    {"w", "W", "ω"},
    {"p", "P", "ρ"},
    {"z", "Z", "2"},
    {"k", "K", "κ"},
    {"t", "+"},
    {".", "·", ",", "'"},
    {"-", "=", "−", "~"},
    {"9", "g", "q"},
    {"a", "α"},
    {"e", "ε", "∈"},
    {"n", "η", "h"},
    {"r", "γ"},
]
_CONF_SYMS = set().union(*CONFUSABLE)


# ------------------------------------------------------------------ harvest
def _strokes_xyp(seq: np.ndarray, scale_y: float) -> list[np.ndarray]:
    """Real pen strokes as (n, 3) [x, y, pressure] in pt; same split and filter as naturalness.seq6d_polys, so
    index k here is stroke k of the layout fit."""
    xs = np.cumsum(seq[:, 0]) * scale_y
    ys = np.cumsum(seq[:, 1]) * scale_y
    out, cur = [], []
    for i in range(len(seq)):
        cur.append((float(xs[i]), float(ys[i]), float(seq[i, 2])))
        if seq[i, 4] > 0.5 or seq[i, 5] > 0.5:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [np.asarray(p, dtype=np.float64) for p in out if len(p) >= 2]


_HW: dict = {}


def _harvest_init() -> None:
    from notability_ai.handwriting import layout_fit as LF

    logging.disable(logging.WARNING)
    LF._init_worker()
    _HW["LF"] = LF


def _bank_key(bank, sym: str) -> str | None:
    """Bank key the engine's pick_size_matched would use for a placed symbol (None: never drawn from the bank)."""
    from notability_ai.handwriting.route1_bank import _ALWAYS_GLYPH_DRAWERS
    from notability_ai.handwriting.symbols import SYMBOL_NAME_MAP

    key = SYMBOL_NAME_MAP.get(sym, sym)
    if key in _ALWAYS_GLYPH_DRAWERS:
        return None
    key = bank._resolve_bank_key(key)
    return key if key in bank.bank else None


def harvest_line(row: dict) -> list[dict]:
    """Clean, whole-stroke real glyph instances of one real line (raw pt coordinates, not yet card units)."""
    LF = _HW["LF"]
    rec = LF._work(row, keep_pts=True)
    if "units" not in rec:
        return []
    bank = LF._W["bank"]
    strokes = _strokes_xyp(LF._W["seqs"][row["id"]], row["scale_y"])
    own, owned, sid = rec["_own"], rec["_owned"], rec["_sid"]
    n_str = len(strokes)
    # per stroke: the unit owning ALL of its dense points (within cap), else -1
    whole = np.full(n_str, -1)
    for k in range(n_str):
        m = sid == k
        o = own[m]
        if owned[m].all() and (o == o[0]).all():
            whole[k] = o[0]
    h = rec["h"]
    pad = LF.IOU_PAD * h
    s_line = rec["global"]["s"]
    base = [u for u in rec["units"] if u["lvl"] == "" and u["sym"] != "_struct"]
    out = []
    for j, u in enumerate(base):
        if not u["unit_ok"] or u["split_with"] or max(u["r"], u["rr"]) >= MAX_RES:
            continue
        key = _bank_key(bank, u["sym"])
        if key is None:
            continue
        i = u["i"]
        ks = np.flatnonzero(whole == i)
        n_mine = int((owned & (own == i)).sum())
        if not len(ks) or n_mine == 0 or sum(int((sid == k).sum()) for k in ks) < COVER * n_mine:
            continue
        pts = [strokes[k] for k in ks]
        allp = np.concatenate(pts)
        box = [*allp[:, :2].min(0), *allp[:, :2].max(0)]
        iou = LF._padded_iou(box, u["fit_box"], pad)
        if iou < MIN_IOU or not strokes_cohere([q[:, :2] for q in pts]):
            continue
        out.append(
            {
                "line_id": row["id"],
                "note": row["note"],
                "label": key,
                "sym": u["sym"],
                "pos": "B" if j == 0 else "E" if j == len(base) - 1 else "M",
                "left": base[j - 1]["sym"] if j > 0 else "",
                "right": base[j + 1]["sym"] if j + 1 < len(base) else "",
                "r": u["r"],
                "rr": u["rr"],
                "iou": round(float(iou), 3),
                "d": u["d"],
                "s_line": s_line,
                "h_line": h,
                "strokes_pt": [p.round(3).tolist() for p in pts],
            }
        )
    return out


def harvest(workers: int = 4, limit: int | None = None) -> list[dict]:
    """Instances from every harvest-split line (parallel; one layout fit per line)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from notability_ai.handwriting import layout_fit as LF
    from notability_ai.handwriting.naturalness import note_split

    notes = {r["id"]: r.get("note", r["id"]) for r in map(json.loads, open(ROUTE2_SEQ / "lines_labeled.jsonl", encoding="utf-8"))}
    rows = [{**r, "note": notes[r["id"]]} for r in LF.candidate_rows() if note_split(notes[r["id"]]) == "harvest"]
    rows.sort(key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    assert all(note_split(r["note"]) == "harvest" for r in rows)
    t0 = time.time()
    out: list[dict] = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_harvest_init) as ex:
        for n, inst in enumerate(ex.map(harvest_line, rows, chunksize=4), 1):
            out.extend(inst)
            if n % 100 == 0:
                log.info("harvest %d/%d lines, %d instances, %.0fs", n, len(rows), len(out), time.time() - t0)
    return out


def strokes_cohere(polys: list[np.ndarray], min_overlap: float = 0.5) -> bool:
    """False if some pen stroke lies mostly beside the rest of the glyph (x-overlap with the other strokes' extent
    below `min_overlap` of the narrower of the two): typically a neighbour's stroke swallowed by the unit (x + ')').
    A '+' or 'B' stem passes (the narrow part lies inside the wide one)."""
    if len(polys) < 2:
        return True
    span = [(float(p[:, 0].min()), float(p[:, 0].max())) for p in polys]
    for k, (a, b) in enumerate(span):
        others = [s for j, s in enumerate(span) if j != k]
        lo, hi = min(o[0] for o in others), max(o[1] for o in others)
        if b < lo or a > hi or min(b, hi) - max(a, lo) < min_overlap * min(b - a, hi - lo):
            return False
    return True


# ------------------------------------------------------------------ card-unit variants
def to_variant(inst: dict, card_xh: float) -> dict:
    """Instance in real-line pt -> card-format variant in card units (line glyph scale -> card x-height)."""
    from notability_ai.handwriting.route1_bank import _pts_to_catmull_bezier_stroke

    f = card_xh / (ENGINE_XH_PT * float(inst["s_line"]))
    allp = np.concatenate([np.asarray(p) for p in inst["strokes_pt"]])
    x0, y0 = allp[:, 0].min(), allp[:, 1].min()
    strokes = []
    for p in inst["strokes_pt"]:
        a = np.asarray(p)
        pts = [(round((x - x0) * f, 3), round((y - y0) * f, 3), round(float(min(3.0, max(0.3, w))), 3)) for x, y, w in a]
        length = float(np.hypot(*np.diff(a[:, :2], axis=0).T).sum())
        st = _pts_to_catmull_bezier_stroke(pts, dur_ms=int(min(900, max(40, 9.0 * length))))
        st["segs"] = [[c if isinstance(c, str) else round(float(c), 3) for c in seg] for seg in st["segs"]]
        strokes.append({**st, "ox": round(float(st["ox"]), 3), "oy": round(float(st["oy"]), 3), "width": 0.58})
    w = float(allp[:, 0].max() - x0) * f
    hh = float(allp[:, 1].max() - y0) * f
    vid = f"wild_{inst['line_id']}_{zlib.crc32(json.dumps(inst['strokes_pt'][0][:2]).encode()) & 0xFFFF:04x}"
    return {
        "id": vid,
        "source": "wild",
        "label": inst["label"],
        "bb": [0.0, 0.0, round(w, 3), round(hh, 3)],
        "w": round(w, 3),
        "h": round(hh, 3),
        "x_height_guide": card_xh,
        "strokes": strokes,
        "wild": {k: inst[k] for k in ("line_id", "note", "sym", "pos", "left", "right", "r", "rr", "iou", "d", "s_line") if k in inst},
    }


# ------------------------------------------------------------------ fidelity classifier
RS = 32


def _raster(polys: list[np.ndarray], rng: random.Random | None = None) -> np.ndarray:
    """Aspect-preserving 32x32 raster of a glyph (polys in any consistent units); optional augmentation."""
    from PIL import Image, ImageDraw

    pts = np.concatenate(polys)[:, :2]
    if rng is not None:
        a = math.radians(rng.uniform(-8, 8))
        sh = rng.uniform(-0.2, 0.2)
        sx, sy = math.exp(rng.uniform(-0.15, 0.15)), math.exp(rng.uniform(-0.15, 0.15))
        M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[sx, sh], [0, sy]])
        c = pts.mean(0)
        polys = [(p[:, :2] - c) @ M.T + c for p in polys]
        pts = np.concatenate(polys)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    s = (RS - 6) / max(x1 - x0, y1 - y0, 1e-3)
    ox = (RS - (x1 - x0) * s) / 2 - x0 * s
    oy = (RS - (y1 - y0) * s) / 2 - y0 * s
    im = Image.new("L", (RS, RS), 0)
    d = ImageDraw.Draw(im)
    pen = 2 if rng is None else rng.choice((1, 2, 2, 3))
    for p in polys:
        xy = [(float(x * s + ox), float(y * s + oy)) for x, y in p[:, :2]]
        if len(xy) >= 2:
            d.line(xy, fill=255, width=pen, joint="curve")
    return np.asarray(im, dtype=np.float32) / 255.0


def _scalars(polys: list[np.ndarray], xh: float) -> np.ndarray:
    pts = np.concatenate(polys)[:, :2]
    w, h = np.maximum(pts.max(0) - pts.min(0), 1e-2 * xh)
    return np.array([math.log(w / h), math.log(h / xh), math.log(w / xh), len(polys) / 3.0], dtype=np.float32)


def _variant_polys(v: dict) -> list[np.ndarray]:
    from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense

    out = []
    for st in v["strokes"]:
        a = sample_bezier_stroke_dense(st, step_pt=0.8)
        if len(a) >= 2:
            out.append(a[:, :2])
    return out


def _classifier():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, n_cls: int):
            super().__init__()

            def blk(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

            self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(96 + 4, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_cls))

        def forward(self, x, z):
            import torch

            return self.head(torch.cat([self.f(x), z], 1))

    return Net


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _fit_classifier(X, Z, y, n_cls: int, epochs: int = 14, seed: int = 0):
    import torch

    torch.manual_seed(seed)
    dev = _device()
    net = _classifier()(n_cls).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt, Zt, yt = torch.tensor(X)[:, None].to(dev), torch.tensor(Z).to(dev), torch.tensor(y).to(dev)
    steps = epochs * ((len(y) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=g).to(dev)
        for b in range(0, len(y), 128):
            idx = perm[b : b + 128]
            loss = torch.nn.functional.cross_entropy(net(Xt[idx], Zt[idx]), yt[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net


def _predict(net, X, Z) -> np.ndarray:
    import torch

    dev = next(net.parameters()).device
    with torch.no_grad():
        out = [
            torch.softmax(net(torch.tensor(X[b : b + 512])[:, None].to(dev), torch.tensor(Z[b : b + 512]).to(dev)), 1).cpu().numpy()
            for b in range(0, len(X), 512)
        ]
    return np.concatenate(out) if out else np.zeros((0, 1))


def fidelity_filter(variants: list[dict], card: dict, folds: int = 5, aug: int = 12, seed: int = 0) -> tuple[list[float], dict]:
    """Cross-fitted classifier probability of each wild variant's own label (card + other-fold wild as training data).

    Folds are by note, so a note's glyphs are never judged by a model trained on that note's ink."""
    import torch

    torch.set_num_threads(4)
    xh = float(card["x_height_guide"])
    classes = sorted(card["symbols"])
    ci = {c: i for i, c in enumerate(classes)}
    rng = random.Random(seed)
    cX, cZ, cy = [], [], []
    for sym, vs in card["symbols"].items():
        for v in vs:
            pl = _variant_polys(v)
            if not pl:
                continue
            for a in range(aug):
                cX.append(_raster(pl, rng if a else None))
                cZ.append(_scalars(pl, float(v.get("x_height_guide", xh))) + np.float32(rng.gauss(0, 0.05) if a else 0.0))
                cy.append(ci[sym])
    cX, cZ, cy = np.stack(cX), np.stack(cZ), np.array(cy)
    log.info("classifier: %d card rasters (%d classes), %d wild", len(cy), len(classes), len(variants))
    wpl = [_variant_polys(v) for v in variants]
    wX = np.stack([_raster(p) for p in wpl])
    wZ = np.stack([_scalars(p, xh) for p in wpl])
    wy = np.array([ci[v["label"]] for v in variants])
    wXa = [np.stack([_raster(p, rng) for p in wpl]) for _ in range(2)]
    fold = np.array([zlib.crc32(v["wild"]["note"].encode()) % folds for v in variants])
    prob = np.zeros(len(variants))
    top = np.zeros(len(variants), dtype=int)
    for f in range(folds):
        tr, te = fold != f, fold == f
        X = np.concatenate([cX, wX[tr], *(a[tr] for a in wXa)])
        Z = np.concatenate([cZ, wZ[tr], wZ[tr], wZ[tr]])
        y = np.concatenate([cy, wy[tr], wy[tr], wy[tr]])
        net = _fit_classifier(X, Z, y, len(classes), seed=seed + f)
        P = _predict(net, wX[te], wZ[te])
        prob[te] = P[np.arange(len(P)), wy[te]]
        top[te] = P.argmax(1)
        log.info("fold %d/%d: %d wild judged, top1 agree %.3f", f + 1, folds, te.sum(), float((top[te] == wy[te]).mean()))
    agree = top == wy
    conf = Counter()
    for v, t, a in zip(variants, top, agree):
        if not a:
            conf[(v["label"], classes[t])] += 1
    return [round(float(p), 4) if a else -round(float(p), 4) for p, a in zip(prob, agree)], {
        "top1_agree": round(float(agree.mean()), 4),
        "top_confusions": [[a, b, n] for (a, b), n in conf.most_common(25)],
    }


def accepted(label: str, p_signed: float) -> bool:
    """p_signed < 0 = the classifier's top-1 was another symbol (always rejected)."""
    if p_signed < 0:
        return False
    return p_signed >= (P_ACCEPT_CONFUSABLE if label in _CONF_SYMS else P_ACCEPT)


def build(out: Path = WILD_CARD, workers: int = 4, limit: int | None = None, raw_cache: Path | None = None) -> dict:
    """Harvest -> card units -> fidelity filter -> wild card JSON (only accepted variants are stored)."""
    card = json.loads(Path(CARD).read_text(encoding="utf-8"))
    xh = float(card["x_height_guide"])
    if raw_cache and raw_cache.exists():
        inst = json.loads(raw_cache.read_text(encoding="utf-8"))
    else:
        inst = harvest(workers, limit)
        if raw_cache:
            raw_cache.write_text(json.dumps(inst), encoding="utf-8")
    variants = [to_variant(i, xh) for i in inst]
    probs, rep = fidelity_filter(variants, card)
    syms: dict[str, list[dict]] = defaultdict(list)
    harvested = Counter(v["label"] for v in variants)
    for v, p in zip(variants, probs):
        v["wild"]["p_cls"] = p
        if accepted(v["label"], p) and strokes_cohere(_variant_polys(v)):
            syms[v["label"]].append(v)
    obj = {
        "version": 1,
        "source": "wild_harvest",
        "split": "harvest",
        "x_height_guide": xh,
        "params": {"min_iou": MIN_IOU, "cover": COVER, "max_res": MAX_RES, "p_accept": P_ACCEPT, "p_accept_confusable": P_ACCEPT_CONFUSABLE},
        "classifier": rep,
        "counts": {k: [len(syms.get(k, [])), n] for k, n in harvested.most_common()},
        "symbols": dict(sorted(syms.items(), key=lambda kv: -len(kv[1]))),
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    return {"instances": len(variants), "accepted": sum(len(v) for v in syms.values()), "symbols": len(syms), **rep}


def refilter(src: Path, out: Path = WILD_CARD) -> dict:
    """Re-apply the current acceptance thresholds to a built wild card (stored p_cls; no re-harvest/retraining).
    Thresholds can only tighten here: rejected instances are not stored."""
    obj = json.loads(Path(src).read_text(encoding="utf-8"))
    syms = {k: [v for v in vs if accepted(k, v["wild"]["p_cls"]) and strokes_cohere(_variant_polys(v))] for k, vs in obj["symbols"].items()}
    obj["symbols"] = {k: vs for k, vs in sorted(syms.items(), key=lambda kv: -len(kv[1])) if vs}
    obj["counts"] = {k: [len(syms.get(k, [])), c[1]] for k, c in obj["counts"].items()}
    obj["params"].update(p_accept=P_ACCEPT, p_accept_confusable=P_ACCEPT_CONFUSABLE)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    return {"accepted": sum(len(v) for v in obj["symbols"].values()), "symbols": len(obj["symbols"])}


# ------------------------------------------------------------------ runtime pool
_POOL_CACHE: dict[str, dict[str, list[dict]]] = {}


def resolve(path: str | Path) -> Path:
    """Knob wild_card -> file (relative paths are under data/penmark_card)."""
    p = Path(path)
    return p if p.is_absolute() else PENMARK / p


def load_symbols(path: str | Path) -> dict[str, list[dict]]:
    """Wild variants per bank key (raw, uncalibrated; cached per path). Missing file -> FileNotFoundError."""
    p = resolve(path)
    k = str(p)
    if k not in _POOL_CACHE:
        if not p.exists():
            raise FileNotFoundError(f"wild card {p} missing; build it with `uv run python -m notability_ai.handwriting.wild_bank build --out {p}`")
        _POOL_CACHE[k] = {s: vs for s, vs in json.loads(p.read_text(encoding="utf-8")).get("symbols", {}).items() if vs}
    return _POOL_CACHE[k]


def select_pool(symbols: dict[str, list[dict]], min_n: int, top: int) -> dict[str, list[dict]]:
    """Symbols with >= min_n variants; top > 0 keeps only the `top` symbols with the most evidence."""
    keep = sorted((s for s, vs in symbols.items() if len(vs) >= min_n), key=lambda s: (-len(symbols[s]), s))
    if top > 0:
        keep = keep[:top]
    return {s: symbols[s] for s in keep}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m notability_ai.handwriting.wild_bank")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="harvest wild glyphs from harvest-split notes into the wild card")
    b.add_argument("--out", type=Path, default=WILD_CARD)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--raw-cache", type=Path, default=None, help="reuse/save raw harvested instances (JSON)")
    r = sub.add_parser("refilter", help="re-apply (tighter) acceptance thresholds to a built wild card")
    r.add_argument("src", type=Path)
    r.add_argument("--out", type=Path, default=WILD_CARD)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.cmd == "build":
        print(json.dumps(build(a.out, a.workers, a.limit, a.raw_cache), ensure_ascii=False))
    elif a.cmd == "refilter":
        print(json.dumps(refilter(a.src, a.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
