"""Naturalness score: how well a CNN tells the engine's lines apart from the user's real lines.

Real side: the user's handwritten lines (data/route2_seq: OCR'd LaTeX label + 6D trajectory, resampled at
2pt arc length by ingest.py). Synthetic side: the current engine rendering the SAME label, so content is
not a cue. Both sides are made geometrically comparable before rasterizing:
  - the engine line is resampled at the arc-length step that equals 2pt at the REAL line's size
    (same polyline coarseness after normalization),
  - single-point strokes are dropped on both sides (the 6D encoder drops them for real lines),
  - rasters are height-normalized with a uniform pen and cropped (never squeezed) to a fixed width.
So the detector can only use shape/spacing/rhythm/proportion differences.

Score = held-out ROC-AUC of a small CNN trained from scratch on the current engine's output
(0.5 = indistinguishable; lower is better). The real subset is fixed (seed 0) so runs are comparable.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
SEQ_DIR = ROOT / "data" / "route2_seq"
CACHE = ROOT / "outputs" / "_naturalness"
H, W = 48, 512
PEN_PX = 2
REAL_STEP_PT = 2.0  # data/route2_seq trajectories were resampled at this arc-length step (ingest.py)
MAX_ASPECT_RATIO = 3.0  # pairs whose real/engine width:height differ more are treated as OCR/segmentation errors
_CJK = re.compile("[　-鿿＀-￯]")
_TEXT_UNSAFE = re.compile(r"[\\{}_^%&#$~]")
_WORD_RUN = re.compile(r"(?<![\\A-Za-z{])([A-Za-z]{2,}(?:[,.;:!?']?\s+[A-Za-z]+)+[,.;:!?]?)")

Poly = List[Tuple[float, float]]


# ------------------------------------------------------------------ label -> engine LaTeX
def engine_latex(label: str, kind: str) -> str:
    r"""OCR labels put prose in math mode; give the engine \text{} for prose so it writes words, not math."""
    label = label.strip()
    if "$" in label:  # mixed with explicit math spans: prose outside $..$, math inside
        parts = label.split("$")
        return "".join(p if i % 2 else (r"\text{" + p + "}" if p.strip() and not _TEXT_UNSAFE.search(p) else p)
                       for i, p in enumerate(parts))
    if kind == "en" and not _TEXT_UNSAFE.search(label):
        return r"\text{" + label + "}"
    if kind in ("en", "mixed") and "\\text" not in label:
        return _WORD_RUN.sub(lambda m: r"\text{" + m.group(1) + "}", label)
    return label


# ------------------------------------------------------------------ geometry -> raster
def seq6d_polys(seq: np.ndarray, scale_y: float) -> List[Poly]:
    xs = np.cumsum(seq[:, 0]) * scale_y
    ys = np.cumsum(seq[:, 1]) * scale_y
    polys, cur = [], []
    for i in range(len(seq)):
        cur.append((float(xs[i]), float(ys[i])))
        if seq[i, 4] > 0.5 or seq[i, 5] > 0.5:
            polys.append(cur)
            cur = []
    if cur:
        polys.append(cur)
    return [p for p in polys if len(p) >= 2]


def _stroke_as_segs(st: dict) -> dict:
    if "pts" in st:
        p = st["pts"]
        return {"ox": p[0][0], "oy": p[0][1],
                "segs": [["M", 0.0, 0.0, 1.0]] + [["L", x - p[0][0], y - p[0][1], 1.0] for x, y, _ in p[1:]]}
    ox, oy, cmds = st["raw_bezier"]
    return {"ox": ox, "oy": oy, "segs": [list(c) for c in cmds]}


def engine_polys(strokes: List[dict], target_h_pt: float) -> List[Poly]:
    """Engine strokes -> polylines sampled at the step that equals REAL_STEP_PT once scaled to target_h_pt."""
    from .route2_trajectories import sample_bezier_stroke_dense

    segs = [_stroke_as_segs(st) for st in strokes]
    fine = [sample_bezier_stroke_dense(s, step_pt=0.5) for s in segs]
    ys = np.concatenate([a[:, 1] for a in fine if len(a)]) if fine else np.zeros(0)
    if len(ys) < 2:
        return []
    k = target_h_pt / max(float(ys.max() - ys.min()), 1e-3)
    step = REAL_STEP_PT / k
    out = []
    for s in segs:
        arr = sample_bezier_stroke_dense(s, step_pt=step)
        if len(arr) >= 2:
            out.append([(float(x), float(y)) for x, y, _ in arr])
    return out


def ink_aspect(polys: List[Poly]) -> float:
    pts = np.array([p for poly in polys for p in poly])
    w, h = pts.max(0) - pts.min(0)
    return float(w / max(h, 1e-3))


def ink_height(polys: List[Poly]) -> float:
    ys = np.array([p[1] for poly in polys for p in poly])
    return float(ys.max() - ys.min())


def rasterize(polys: List[Poly]) -> Optional[np.ndarray]:
    """Uniform pen; ink height -> H-8 px; left-aligned and cropped (not squeezed) to W px."""
    pts = np.array([p for poly in polys for p in poly], dtype=np.float64)
    if len(pts) < 2:
        return None
    x0, y0 = pts.min(0)
    s = (H - 8) / max(float(pts[:, 1].max() - y0), 1e-3)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for poly in polys:
        d.line([((x - x0) * s + 4, (y - y0) * s + 4) for x, y in poly], fill=255, width=PEN_PX, joint="curve")
    return np.asarray(im, dtype=np.uint8)


# ------------------------------------------------------------------ datasets
def _select(r: dict, keys) -> bool:
    lab = (r.get("label") or "").strip()
    return (r["id"] in keys and r.get("kind") in ("math", "en", "mixed") and 3 <= len(lab) <= 70
            and not _CJK.search(lab) and r.get("num_strokes", 0) <= 120)


def _cache_key(limit: int) -> str:
    h = hashlib.sha1()
    for f in ("trajectories_6d.npz", "lines_labeled.jsonl"):
        st = (SEQ_DIR / f).stat()
        h.update(f"{f}:{st.st_size}:{int(st.st_mtime)}".encode())
    h.update(f"{H},{W},{PEN_PX},{REAL_STEP_PT},{limit}".encode())
    for fn in (rasterize, seq6d_polys, _select):
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:12]


def real_lines(limit: int = 4000) -> List[dict]:
    """Fixed (seed 0) subset of labeled real lines: id, label, kind, ink height (pt), aspect, raster."""
    cache = CACHE / f"real_{_cache_key(limit)}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return [dict(id=i, label=l, kind=k, h_pt=float(h), aspect=float(a), img=im)
                for i, l, k, h, a, im in zip(z["ids"], z["labels"], z["kinds"], z["h_pt"], z["aspect"], z["imgs"])]
    seqs = np.load(SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)
    keys = set(seqs.files)
    rows = [r for r in map(json.loads, open(SEQ_DIR / "lines_labeled.jsonl", encoding="utf-8")) if _select(r, keys)]
    random.Random(0).shuffle(rows)
    out = []
    for r in rows:
        polys = seq6d_polys(seqs[r["id"]], float(r["norm"]["scale_y"]))
        img = rasterize(polys) if polys else None
        if img is not None and ink_height(polys) > 1.0:
            out.append(dict(id=r["id"], label=r["label"].strip(), kind=r["kind"], h_pt=ink_height(polys),
                            aspect=ink_aspect(polys), img=img))
        if len(out) >= limit:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("real_*.npz"):
        old.unlink()
    np.savez_compressed(cache, ids=np.array([o["id"] for o in out]), labels=np.array([o["label"] for o in out], dtype=object),
                        kinds=np.array([o["kind"] for o in out]), h_pt=np.array([o["h_pt"] for o in out]),
                        aspect=np.array([o["aspect"] for o in out]), imgs=np.stack([o["img"] for o in out]))
    return out


def synth_lines(real: List[dict], seed: int = 0, fontsize: float = 13.0) -> List[Tuple[Optional[dict], str]]:
    """Engine rendering of each real line's label -> ({img, aspect} | None, reason)."""
    from .route1_bank import LosslessPersonalBank
    from .tex_box_engine import layout_latex_line_texbox

    bank = LosslessPersonalBank(str(ROOT / "data" / "penmark_card" / "personal_card.json"), seed=seed)
    rng = random.Random(seed)
    out: List[Tuple[Optional[dict], str]] = []
    for r in real:
        before = sum(bank.missing.values())
        try:
            sts, _, _ = layout_latex_line_texbox(engine_latex(r["label"], r["kind"]), 0.0, 0.0, bank, rng,
                                                 fontsize=fontsize, max_width=1e9)
        except Exception:
            out.append((None, "render_error"))
            continue
        if sum(bank.missing.values()) > before:
            out.append((None, "missing_glyph"))
            continue
        polys = engine_polys(sts, r["h_pt"]) if sts else []
        img = rasterize(polys) if polys else None
        out.append(({"img": img, "aspect": ink_aspect(polys)}, "") if img is not None else (None, "render_error"))
    return out


# ------------------------------------------------------------------ classifier
def _model():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, 1))


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from scipy.stats import rankdata

    ranks = rankdata(s)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _shift(x, dx: int):
    """Zero-padded horizontal shift (no wrap-around)."""
    import torch

    if dx == 0:
        return x
    out = torch.zeros_like(x)
    if dx > 0:
        out[..., dx:] = x[..., :-dx]
    else:
        out[..., :dx] = x[..., -dx:]
    return out


def _core_ratio(img: np.ndarray) -> float:
    rows = img.astype(float).sum(1)
    nz = np.where(rows > 0)[0]
    return float((rows > 0.35 * rows.max()).sum() / (nz[-1] - nz[0] + 1))


def _train_eval(keep, seed: int, epochs: int):
    """Train a fresh detector on a seed-specific split; return (test ids, test logits [real..., engine...], acc)."""
    import torch

    torch.manual_seed(seed)
    n = len(keep)
    idx = np.random.RandomState(seed).permutation(n)
    n_te = n // 5
    te, tr = idx[:n_te], idx[n_te:]

    def xy(ids):
        x = np.concatenate([np.stack([keep[i][0]["img"] for i in ids]), np.stack([keep[i][1]["img"] for i in ids])])
        y = np.concatenate([np.zeros(len(ids)), np.ones(len(ids))])  # 1 = engine
        return torch.tensor(x[:, None] / 255.0, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    xtr, ytr = xy(tr)
    xte, yte = xy(te)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = _model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * ((len(xtr) + 63) // 64))
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(xtr), generator=g)
        for k in range(0, len(perm), 64):
            b = perm[k:k + 64]
            xb = _shift(xtr[b], int(torch.randint(-6, 7, (1,), generator=g)))
            opt.zero_grad()
            lossf(m(xb.to(dev)).squeeze(1), ytr[b].to(dev)).backward()
            opt.step()
            sched.step()
    m.eval()
    with torch.no_grad():
        s = torch.cat([m(xte[k:k + 256].to(dev)).squeeze(1).cpu() for k in range(0, len(xte), 256)]).numpy()
    return te, s, float(((s > 0) == (yte.numpy() == 1)).mean())


def score(limit: int = 4000, epochs: int = 8, seed: int = 0, repeats: int = 3, diag: bool = True) -> Dict:
    t0 = time.time()
    real = real_lines(limit=limit)
    synth = synth_lines(real, seed=seed)
    skipped: Dict[str, int] = {}
    keep = []
    for r, (s, why) in zip(real, synth):
        if s is not None and not (1 / MAX_ASPECT_RATIO <= r["aspect"] / s["aspect"] <= MAX_ASPECT_RATIO):
            s, why = None, "aspect_mismatch"
        if s is None:
            skipped[why] = skipped.get(why, 0) + 1
        else:
            keep.append((r, s))
    n = len(keep)
    aucs, accs = [], []
    for rep in range(repeats):
        te, s, acc = _train_eval(keep, seed + rep, epochs)
        aucs.append(_auc(np.r_[np.zeros(len(te)), np.ones(len(te))], s))
        accs.append(acc)
    en = [(r, sy) for r, sy in keep if r["kind"] == "en"]
    res = {
        "auc": round(float(np.mean(aucs)), 4), "auc_std": round(float(np.std(aucs)), 4),
        "acc": round(float(np.mean(accs)), 4), "pairs": n, "repeats": repeats, "skipped": skipped, "secs": None,
        # interpretable gaps (real vs engine on the same text; ratios of ink height)
        "metrics": {
            "log_aspect_real_over_engine": round(float(np.median([np.log(r["aspect"] / sy["aspect"]) for r, sy in keep])), 3),
            "en_core_real": round(float(np.median([_core_ratio(r["img"]) for r, _ in en])), 3) if en else None,
            "en_core_engine": round(float(np.median([_core_ratio(sy["img"]) for _, sy in en])), 3) if en else None,
        },
    }
    if diag:
        res["worst"] = str(_diag_sheet(keep, te, s[len(te):]))
    res["secs"] = round(time.time() - t0, 1)
    return res


def _diag_sheet(keep, te, s_engine, k: int = 10) -> Path:
    """The k engine test lines the detector was surest about, each under its real counterpart."""
    top = np.argsort(-s_engine)[:k]
    sheet = Image.new("L", (W, (2 * H + 6) * k), 128)
    for j, t in enumerate(top):
        r, sy = keep[te[t]]
        y = j * (2 * H + 6)
        sheet.paste(Image.fromarray(255 - r["img"]), (0, y))
        sheet.paste(Image.fromarray(255 - sy["img"]), (0, y + H))
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "worst.png"
    sheet.save(out)
    (CACHE / "worst.txt").write_text("\n".join(f"{j}: {keep[te[t]][0]['label']}" for j, t in enumerate(top)),
                                     encoding="utf-8")
    return out
