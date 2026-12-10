"""Naturalness score: how well a CNN tells the engine's lines apart from the user's real lines.

Real side: the user's handwritten lines (data/route2_seq, OCR'd LaTeX label + 6D trajectory).
Synthetic side: the current engine rendering the SAME label, so content cannot be used as a cue.
Both sides become identical-style rasters (uniform pen, height-normalized), so the classifier can
only use geometry: glyph shapes, spacing, rhythm, baseline, sizes.

Score = held-out ROC-AUC of a small CNN trained from scratch on the current engine's output.
0.5 means indistinguishable; lower is better. The classifier is retrained on every run, so the
number tracks the engine instead of rewarding overfit to one fixed detector.
"""
from __future__ import annotations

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
_CJK = re.compile(r"[　-鿿＀-￯]")

Poly = List[Tuple[float, float]]
_WORDS = re.compile(r"(?<![\\A-Za-z{])([A-Za-z]{2,}(?: +[A-Za-z]+)+)")
MAX_ASPECT_RATIO = 2.2  # drop pairs whose real/synthetic width:height differ more (mis-segmented or mislabeled)


def prose_to_text(label: str) -> str:
    r"""OCR labels write plain words in math mode; wrap word runs in \text{} so spaces survive."""
    if "\\text" in label or "\\mathrm" in label:
        return label
    return _WORDS.sub(lambda m: "\\text{" + m.group(1) + "}", label)


def _aspect(img: np.ndarray) -> float:
    cols = np.where(img.max(0) > 0)[0]
    rows = np.where(img.max(1) > 0)[0]
    return (cols[-1] - cols[0] + 1) / max(rows[-1] - rows[0] + 1, 1) if len(cols) and len(rows) else 0.0


# ------------------------------------------------------------------ geometry -> raster
REAL_STEP_PT = 2.0  # data/route2_seq trajectories were resampled at this arc-length step (ingest.py)


def engine_polys(st: dict) -> List[Poly]:
    """Engine stroke -> polyline resampled exactly like the real trajectories (same 2pt arc-length step)."""
    from .route2_trajectories import sample_bezier_stroke_dense

    if "pts" in st:
        p = st["pts"]
        segs = [["M", 0.0, 0.0, 1.0]] + [["L", x - p[0][0], y - p[0][1], 1.0] for x, y, _ in p[1:]]
        ns = {"ox": p[0][0], "oy": p[0][1], "segs": segs}
    else:
        ox, oy, cmds = st["raw_bezier"]
        ns = {"ox": ox, "oy": oy, "segs": [list(c) for c in cmds]}
    arr = sample_bezier_stroke_dense(ns, step_pt=REAL_STEP_PT)
    return [[(float(x), float(y)) for x, y, _ in arr]]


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
    return [p for p in polys if len(p) >= 1]


def rasterize(polys: List[Poly]) -> Optional[np.ndarray]:
    """Uniform-pen raster: ink bbox height -> H-8 px (width capped at W), left/center aligned."""
    pts = np.array([p for poly in polys for p in poly], dtype=np.float64)
    if len(pts) < 2:
        return None
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    h = max(y1 - y0, 1e-3)
    s = (H - 8) / h
    if (x1 - x0) * s > W - 8:
        s = (W - 8) / max(x1 - x0, 1e-3)
    oy = (H - (y1 - y0) * s) / 2
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for poly in polys:
        q = [((x - x0) * s + 4, (y - y0) * s + oy) for x, y in poly]
        if len(q) == 1:
            d.ellipse([q[0][0] - 1, q[0][1] - 1, q[0][0] + 1, q[0][1] + 1], fill=255)
        else:
            d.line(q, fill=255, width=2, joint="curve")
    return np.asarray(im, dtype=np.uint8)


# ------------------------------------------------------------------ datasets
def real_lines(limit: int = 4000, seed: int = 0) -> List[dict]:
    """Labeled real lines usable for pairing (no CJK, moderate length), deterministic subset."""
    cache = CACHE / f"real_{limit}_{seed}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return [{"id": i, "label": l, "img": im} for i, l, im in zip(z["ids"], z["labels"], z["imgs"])]
    seqs = np.load(SEQ_DIR / "trajectories_6d.npz", allow_pickle=True)
    keys = set(seqs.files)
    rows = []
    for ln in open(SEQ_DIR / "lines_labeled.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        lab = (r.get("label") or "").strip()
        if (r["id"] in keys and r.get("kind") in ("math", "en", "mixed") and 3 <= len(lab) <= 70
                and not _CJK.search(lab) and r.get("num_strokes", 0) <= 120):
            rows.append(r)
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        img = rasterize(seq6d_polys(seqs[r["id"]], float(r["norm"]["scale_y"])))
        if img is not None:
            out.append({"id": r["id"], "label": r["label"].strip(), "img": img})
        if len(out) >= limit:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array([o["id"] for o in out]), labels=np.array([o["label"] for o in out], dtype=object),
                        imgs=np.stack([o["img"] for o in out]))
    return out


def synth_lines(labels: List[str], seed: int = 0, fontsize: float = 13.0) -> List[Optional[np.ndarray]]:
    """Render each label with the current engine; None where it errors or needs a missing glyph."""
    from .route1_bank import LosslessPersonalBank
    from .tex_box_engine import layout_latex_line_texbox

    bank = LosslessPersonalBank(str(ROOT / "data" / "penmark_card" / "personal_card.json"), seed=seed)
    rng = random.Random(seed)
    out: List[Optional[np.ndarray]] = []
    for lab in labels:
        before = sum(bank.missing.values())
        try:
            sts, _, _ = layout_latex_line_texbox(lab, 0.0, 0.0, bank, rng, fontsize=fontsize, max_width=1e9)
        except Exception:
            out.append(None)
            continue
        if sum(bank.missing.values()) > before or not sts:
            out.append(None)
            continue
        out.append(rasterize([p for st in sts for p in engine_polys(st)]))
    return out


# ------------------------------------------------------------------ classifier
def _model():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, 1))


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(limit: int = 4000, epochs: int = 8, seed: int = 0, diag: bool = True) -> Dict:
    import torch

    t0 = time.time()
    torch.manual_seed(seed)
    real = real_lines(limit=limit)
    synth = synth_lines([prose_to_text(r["label"]) for r in real], seed=seed)

    def ok(r, s):
        if s is None:
            return False
        ra, sa = _aspect(r["img"]), _aspect(s)
        return ra > 0 and sa > 0 and 1 / MAX_ASPECT_RATIO <= ra / sa <= MAX_ASPECT_RATIO

    keep = [(r, s) for r, s in zip(real, synth) if ok(r, s)]
    pairs = [(r["img"], s) for r, s in keep]
    labels = [r["label"] for r, _ in keep]
    n = len(pairs)
    idx = np.random.RandomState(seed).permutation(n)
    n_te = n // 5
    te, tr = idx[:n_te], idx[n_te:]

    def xy(ids):
        x = np.concatenate([np.stack([pairs[i][0] for i in ids]), np.stack([pairs[i][1] for i in ids])])
        y = np.concatenate([np.zeros(len(ids)), np.ones(len(ids))])  # 1 = synthetic
        return torch.tensor(x[:, None] / 255.0, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    xtr, ytr = xy(tr)
    xte, yte = xy(te)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = _model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(xtr), generator=g)
        for k in range(0, len(perm), 64):
            b = perm[k:k + 64]
            xb = xtr[b]
            shift = int(torch.randint(-6, 7, (1,), generator=g))  # small jitter, both classes alike
            xb = torch.roll(xb, shifts=shift, dims=3)
            opt.zero_grad()
            loss = lossf(m(xb.to(dev)).squeeze(1), ytr[b].to(dev))
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        s = torch.cat([m(xte[k:k + 256].to(dev)).squeeze(1).cpu() for k in range(0, len(xte), 256)]).numpy()
    y = yte.numpy()
    res = {"auc": round(_auc(y, s), 4), "acc": round(float(((s > 0) == (y == 1)).mean()), 4),
           "pairs": n, "test_pairs": int(n_te), "skipped": len(real) - n, "secs": round(time.time() - t0, 1)}
    if diag:
        res["worst"] = str(_diag_sheet(pairs, labels, te, s[n_te:]))
    return res


def _diag_sheet(pairs, labels, te, s_synth, k: int = 10) -> Path:
    """The k synthetic test lines the detector was surest about, each above its real counterpart."""
    top = np.argsort(-s_synth)[:k]
    sheet = Image.new("L", (W, (2 * H + 6) * k), 128)
    for j, t in enumerate(top):
        i = te[t]
        y = j * (2 * H + 6)
        sheet.paste(Image.fromarray(255 - pairs[i][0]), (0, y))
        sheet.paste(Image.fromarray(255 - pairs[i][1]), (0, y + H))
    out = CACHE / "worst.png"
    CACHE.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    (CACHE / "worst.txt").write_text("\n".join(f"{j}: {labels[te[t]]}" for j, t in enumerate(top)), encoding="utf-8")
    return out
