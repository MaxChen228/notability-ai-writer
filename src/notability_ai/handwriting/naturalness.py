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

Two protocols (`score(...)` picks v2 when any v2 argument is given):
  v1 (legacy `nbw score`): first `limit` lines of a seed-0 shuffle, one engine seed, `repeats` detectors.
  v2 (A/B harness): the pair universe is fixed (a note-hash split and/or a pairs file); every seed s renders the
     engine with per-line common random numbers (rng keyed by (s, line id), so a change that touches one line
     does not reshuffle the others) and trains a detector on a fold keyed by (s, line id); results are the
     mean over seeds. Labels go through `prep_label` (OCR syntax fixes; unrenderable/garbled labels excluded),
     training rasters get pen-width/blur augmentation, skips are reported (`skip_rate`, pessimistic AUC) and
     sliced AUCs (`auc_clean`, `auc_by_kind`) separate label/ink mismatch from naturalness.
Note splits (`note_split`): opt = tune/select on it, audit = report only, harvest = the only notes whose real
ink may be copied into the engine (never evaluate on harvest after harvesting).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import random
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import rankdata

from notability_ai.handwriting import engine_knobs
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense
from notability_ai.handwriting.strokes import stroke_as_segs
from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox
from notability_ai.paths import CARD, OUTPUTS, ROUTE2_SEQ

CACHE = OUTPUTS / "_naturalness"
H, W = 48, 512
PEN_PX = 2
REAL_STEP_PT = 2.0  # data/route2_seq trajectories were resampled at this arc-length step (ingest.py)
MAX_ASPECT_RATIO = 3.0  # pairs whose real/engine width:height differ more are treated as OCR/segmentation errors
_CJK = re.compile("[　-鿿＀-￯]")
_TEXT_UNSAFE = re.compile(r"[\\{}_^%&#$~]")
_WORD_RUN = re.compile(r"(?<![\\A-Za-z{])([A-Za-z]{2,}(?:[,.;:!?']?\s+[A-Za-z]+)+[,.;:!?]?)")

Poly = list[tuple[float, float]]

# ------------------------------------------------------------------ note split (v2)
# Stable 40/30/30 split of SOURCE NOTES (lines of one note share session/style, so they never straddle splits).
# Salt picked once among "nbw-split-0..199" as the best match to 40/30/30 in line share and per-kind share
# (5302 eligible lines: opt 2124, audit 1582, harvest 1596). Never change these constants: E3 harvests ink
# from `harvest` notes and every reported number is on `audit`.
SPLIT_SALT = "nbw-split-109:"
SPLIT_BUCKETS = {"opt": range(0, 4), "audit": range(4, 7), "harvest": range(7, 10)}
SPLITS = tuple(SPLIT_BUCKETS)


def note_split(note: str) -> str:
    b = zlib.crc32((SPLIT_SALT + note).encode()) % 10
    return next(k for k, r in SPLIT_BUCKETS.items() if b in r)


# ------------------------------------------------------------------ label -> engine LaTeX
def engine_latex(label: str, kind: str) -> str:
    r"""OCR labels put prose in math mode; give the engine \text{} for prose so it writes words, not math."""
    label = label.strip()
    if "$" in label:  # mixed with explicit math spans: prose outside $..$, math inside
        parts = label.split("$")
        return "".join(p if i % 2 else (r"\text{" + p + "}" if p.strip() and not _TEXT_UNSAFE.search(p) else p) for i, p in enumerate(parts))
    if kind == "en" and not _TEXT_UNSAFE.search(label):
        return r"\text{" + label + "}"
    if kind in ("en", "mixed") and "\\text" not in label:
        return _WORD_RUN.sub(lambda m: r"\text{" + m.group(1) + "}", label)
    return label


# OCR label syntax the engine's parser rejects (diag-stats errcat: ~230 of 4000 lines were render_error).
_LABEL_GARBLED = re.compile(r"[\x00-\x1f\x7f]|\\\\|\\begin\b|\\(?:[dt]?frac|sqrt)\s*\{\s*\}")
_INLINE_MATH = re.compile(r"\\\(|\\\)|\\\[|\\\]")
_GE_LE = re.compile(r"\\(ge|le)(?![A-Za-z])")
_FRAC_ARG = r"\s*(?:\{([^{}]*)\}|([0-9A-Za-z]))"
_FRAC_SHORT = re.compile(r"\\([dt]?frac)" + _FRAC_ARG + _FRAC_ARG)
_SQRT_SHORT = re.compile(r"\\sqrt(?:\s+([0-9A-Za-z])|([0-9]))")
_PLACEHOLDER_Q = re.compile(r"(?<![A-Za-z])\?")  # OCR's "unreadable" marker; a question mark after a word is prose


def _frac_braced(m: re.Match) -> str:
    num = m.group(2) if m.group(2) is not None else m.group(3)
    den = m.group(4) if m.group(4) is not None else m.group(5)
    return "\\" + m.group(1) + "{" + num + "}{" + den + "}"


def prep_label(label: str, kind: str) -> str | None:
    r"""v2 label preprocessing: None = exclude the line (OCR-unreadable '?' placeholders, control chars from bad
    escapes, multi-line / \\ / environments, empty \frac{}{} or \sqrt{} placeholders). Otherwise fix syntax only:
    \( \) \[ \] -> $, \ge/\le -> \geq/\leq, \frac12 -> \frac{1}{2}, \sqrt5 -> \sqrt{5}. Content is unchanged."""
    label = label.strip()
    if _LABEL_GARBLED.search(label) or ("?" in label and (kind == "math" or _PLACEHOLDER_Q.search(label))):
        return None
    label = _INLINE_MATH.sub("$", label)
    label = _GE_LE.sub(lambda m: "\\" + m.group(1) + "q", label)
    label = _FRAC_SHORT.sub(_frac_braced, label)
    label = _SQRT_SHORT.sub(lambda m: "\\sqrt{" + (m.group(1) or m.group(2)) + "}", label)
    return label.strip()


# ------------------------------------------------------------------ geometry -> raster
def seq6d_polys(seq: np.ndarray, scale_y: float) -> list[Poly]:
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


def engine_polys(strokes: list[dict], target_h_pt: float) -> list[Poly]:
    """Engine strokes -> polylines sampled at the step that equals REAL_STEP_PT once scaled to target_h_pt."""
    segs = [stroke_as_segs(st) for st in strokes]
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


def ink_aspect(polys: list[Poly]) -> float:
    pts = np.array([p for poly in polys for p in poly])
    w, h = pts.max(0) - pts.min(0)
    return float(w / max(h, 1e-3))


def ink_height(polys: list[Poly]) -> float:
    ys = np.array([p[1] for poly in polys for p in poly])
    return float(ys.max() - ys.min())


def rasterize(polys: list[Poly], pen: int = PEN_PX) -> np.ndarray | None:
    """Uniform pen; ink height -> H-8 px; left-aligned and cropped (not squeezed) to W px."""
    pts = np.array([p for poly in polys for p in poly], dtype=np.float64)
    if len(pts) < 2:
        return None
    x0, y0 = pts.min(0)
    s = (H - 8) / max(float(pts[:, 1].max() - y0), 1e-3)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for poly in polys:
        d.line([((x - x0) * s + 4, (y - y0) * s + 4) for x, y in poly], fill=255, width=pen, joint="curve")
    return np.asarray(im, dtype=np.uint8)


# ------------------------------------------------------------------ datasets
def _select(r: dict, keys) -> bool:
    lab = (r.get("label") or "").strip()
    return r["id"] in keys and r.get("kind") in ("math", "en", "mixed") and 3 <= len(lab) <= 70 and not _CJK.search(lab) and r.get("num_strokes", 0) <= 120


def _cache_key(limit: int) -> str:
    h = hashlib.sha1()
    for f in ("trajectories_6d.npz", "lines_labeled.jsonl"):
        st = (ROUTE2_SEQ / f).stat()
        h.update(f"{f}:{st.st_size}:{int(st.st_mtime)}".encode())
    h.update(f"{H},{W},{PEN_PX},{REAL_STEP_PT},{limit}".encode())
    for fn in (rasterize, seq6d_polys, _select):
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:12]


def real_lines(limit: int = 4000) -> list[dict]:
    """Fixed (seed 0) subset of labeled real lines: id, label, kind, ink height (pt), aspect, raster."""
    cache = CACHE / f"real_{_cache_key(limit)}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return [
            dict(id=i, label=l, kind=k, h_pt=float(h), aspect=float(a), img=im)
            for i, l, k, h, a, im in zip(z["ids"], z["labels"], z["kinds"], z["h_pt"], z["aspect"], z["imgs"])
        ]
    seqs = np.load(ROUTE2_SEQ / "trajectories_6d.npz", allow_pickle=True)
    keys = set(seqs.files)
    rows = [r for r in map(json.loads, open(ROUTE2_SEQ / "lines_labeled.jsonl", encoding="utf-8")) if _select(r, keys)]
    random.Random(0).shuffle(rows)
    out = []
    for r in rows:
        polys = seq6d_polys(seqs[r["id"]], float(r["norm"]["scale_y"]))
        img = rasterize(polys) if polys else None
        if img is not None and ink_height(polys) > 1.0:
            out.append(dict(id=r["id"], label=r["label"].strip(), kind=r["kind"], h_pt=ink_height(polys), aspect=ink_aspect(polys), img=img))
        if len(out) >= limit:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("real_*.npz"):
        old.unlink()
    np.savez_compressed(
        cache,
        ids=np.array([o["id"] for o in out]),
        labels=np.array([o["label"] for o in out], dtype=object),
        kinds=np.array([o["kind"] for o in out]),
        h_pt=np.array([o["h_pt"] for o in out]),
        aspect=np.array([o["aspect"] for o in out]),
        imgs=np.stack([o["img"] for o in out]),
    )
    return out


log = logging.getLogger(__name__)


def _render_one(bank, rng: random.Random, latex: str, h_pt: float, fontsize: float = 13.0, layout=None, pen: int = PEN_PX, keep_polys: bool = False):
    """One label through the engine -> ({img, aspect[, polys]} | None, skip reason)."""
    before = sum(bank.missing.values())
    try:
        sts, _, _ = layout_latex_line_texbox(latex, 0.0, 0.0, bank, rng, fontsize=fontsize, max_width=1e9, layout=layout)
    except Exception:
        log.warning("render failed for latex=%r", latex, exc_info=True)
        return None, "render_error"
    if sum(bank.missing.values()) > before:
        return None, "missing_glyph"
    polys = engine_polys(sts, h_pt) if sts else []
    img = rasterize(polys, pen) if polys else None
    if img is None:
        return None, "render_error"
    out = {"img": img, "aspect": ink_aspect(polys)}
    if keep_polys:
        out["polys"] = polys
    return out, ""


def synth_lines(real: list[dict], seed: int = 0, fontsize: float = 13.0, layout=None) -> list[tuple[dict | None, str]]:
    """Engine rendering of each real line's label -> ({img, aspect} | None, reason)."""
    bank = LosslessPersonalBank(str(CARD), seed=seed)
    rng = random.Random(seed)
    return [_render_one(bank, rng, engine_latex(r["label"], r["kind"]), r["h_pt"], fontsize, layout) for r in real]


# ------------------------------------------------------------------ v2 data: all eligible lines + per-line CRN synthesis
def _cache_key_v2(pen: int) -> str:
    h = hashlib.sha1(b"v2")
    for f in ("trajectories_6d.npz", "lines_labeled.jsonl"):
        st = (ROUTE2_SEQ / f).stat()
        h.update(f"{f}:{st.st_size}:{int(st.st_mtime)}".encode())
    h.update(f"{H},{W},{pen},{REAL_STEP_PT}".encode())
    for fn in (rasterize, seq6d_polys, _select):
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:12]


def real_lines_all(pen: int = PEN_PX) -> list[dict]:
    """Every eligible labeled real line (sorted by id): id, note, label, kind, h_pt, aspect, img, polys. Cached."""
    cache = CACHE / f"real2_{_cache_key_v2(pen)}_p{pen}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return [
            dict(id=str(i), note=str(n), label=str(lb), kind=str(k), h_pt=float(h), aspect=float(a), img=im, polys=list(pl))
            for i, n, lb, k, h, a, im, pl in zip(z["ids"], z["notes"], z["labels"], z["kinds"], z["h_pt"], z["aspect"], z["imgs"], z["polys"])
        ]
    seqs = np.load(ROUTE2_SEQ / "trajectories_6d.npz", allow_pickle=True)
    keys = set(seqs.files)
    rows = sorted((r for r in map(json.loads, open(ROUTE2_SEQ / "lines_labeled.jsonl", encoding="utf-8")) if _select(r, keys)), key=lambda r: r["id"])
    out = []
    for r in rows:
        polys = seq6d_polys(seqs[r["id"]], float(r["norm"]["scale_y"]))
        img = rasterize(polys, pen) if polys else None
        if img is not None and ink_height(polys) > 1.0:
            pl = [np.asarray(p, dtype=np.float32) for p in polys]
            out.append(
                dict(
                    id=r["id"],
                    note=r.get("note", r["id"]),
                    label=r["label"].strip(),
                    kind=r["kind"],
                    h_pt=ink_height(polys),
                    aspect=ink_aspect(polys),
                    img=img,
                    polys=pl,
                )
            )
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob(f"real2_*_p{pen}.npz"):
        old.unlink()
    poly_arr = np.empty(len(out), dtype=object)
    poly_arr[:] = [o["polys"] for o in out]
    np.savez_compressed(
        cache,
        ids=np.array([o["id"] for o in out]),
        notes=np.array([o["note"] for o in out], dtype=object),
        labels=np.array([o["label"] for o in out], dtype=object),
        kinds=np.array([o["kind"] for o in out]),
        h_pt=np.array([o["h_pt"] for o in out]),
        aspect=np.array([o["aspect"] for o in out]),
        imgs=np.stack([o["img"] for o in out]),
        polys=poly_arr,
    )
    return out


def universe(split: str = "all", pairs_file: str | Path | None = None, label_fix: bool = True, pen: int = PEN_PX) -> tuple[list[dict], dict]:
    """The fixed v2 pair universe: eligible lines in `split` (and in `pairs_file`, one id per line or a JSON list),
    each with `latex` (what the engine is asked to write). Returns (rows, label-prep counts)."""
    if split != "all" and split not in SPLITS:
        raise ValueError(f"note split must be one of {('all', *SPLITS)}, got {split!r}")
    rows = [r for r in real_lines_all(pen) if split == "all" or note_split(r["note"]) == split]
    if pairs_file:
        txt = Path(pairs_file).read_text(encoding="utf-8").strip()
        ids = set(json.loads(txt)) if txt.startswith("[") else {ln.strip() for ln in txt.splitlines() if ln.strip()}
        rows = [r for r in rows if r["id"] in ids]
    prep = {"excluded": 0, "rewritten": 0}
    out = []
    for r in rows:
        lab = prep_label(r["label"], r["kind"]) if label_fix else r["label"]
        if lab is None:
            prep["excluded"] += 1
            continue
        prep["rewritten"] += lab != r["label"]
        out.append({**r, "latex": engine_latex(lab, r["kind"]), "label_eff": lab})
    return out, prep


_W: dict = {}


def _synth_init(knobs: dict, layout_var: float | None) -> None:
    logging.disable(logging.WARNING)
    engine_knobs.set_knobs(knobs)
    _W["bank"] = LosslessPersonalBank(str(CARD), seed=0)
    _W["layout"] = None
    if layout_var is not None:
        from notability_ai.handwriting.layout_stats import BANK, LayoutBank

        _W["layout"] = LayoutBank.load(BANK)
        _W["layout"].variability = layout_var


def _synth_seed(job: tuple[int, list[tuple[str, str, float]], int, bool]) -> list[tuple[dict | None, str]]:
    """Render every (id, latex, h_pt) for one seed; per-line state keyed by (seed, id) = common random numbers."""
    from notability_ai.handwriting.layout_fit import _reset_bank

    seed, items, pen, keep_polys = job
    bank = _W["bank"]
    out = []
    for lid, latex, h_pt in items:
        key = f"{seed}:{lid}"
        _reset_bank(bank, key)
        out.append(_render_one(bank, random.Random(key), latex, h_pt, layout=_W["layout"], pen=pen, keep_polys=keep_polys))
    return out


def synth_seeds(rows: list[dict], seeds: list[int], layout_var: float | None = None, pen: int = PEN_PX, keep_polys: bool = False) -> dict[int, list]:
    """Engine renders of `rows` for every seed (one worker process per seed; knobs are forwarded)."""
    items = [(r["id"], r["latex"], r["h_pt"]) for r in rows]
    knobs = engine_knobs.overrides()
    jobs = [(sd, items, pen, keep_polys) for sd in seeds]
    nproc = max(1, min(len(seeds), (os.cpu_count() or 2) - 1))
    if nproc == 1:
        _synth_init(knobs, layout_var)
        try:
            return {sd: _synth_seed(j) for sd, j in zip(seeds, jobs)}
        finally:
            logging.disable(logging.NOTSET)
    import multiprocessing as mp

    with ProcessPoolExecutor(nproc, mp_context=mp.get_context("spawn"), initializer=_synth_init, initargs=(knobs, layout_var)) as ex:
        return dict(zip(seeds, ex.map(_synth_seed, jobs)))


# ------------------------------------------------------------------ classifier
def _model():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, 1))


def _auc(y: np.ndarray, s: np.ndarray) -> float:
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


def _dilate(x, k: int):
    """Grey-level dilation by a k x k square (pen-1 raster -> ~pen-k raster)."""
    import torch.nn.functional as F

    if k <= 1:
        return x
    lo = (k - 1) // 2
    return F.max_pool2d(F.pad(x, (lo, k - 1 - lo, lo, k - 1 - lo)), k, stride=1)


def _augment(x, g):
    """Per-sample pen width 1-3 px (dilating pen-1 rasters) and, for half the samples, Gaussian blur sigma 0.3-1.0 px.
    Applied identically to both classes so the detector cannot key on stroke width / anti-aliasing."""
    import torch
    import torch.nn.functional as F

    b = len(x)
    w = torch.randint(1, 4, (b,), generator=g).view(-1, 1, 1, 1).to(x.device)
    x = torch.where(w == 1, x, torch.where(w == 2, _dilate(x, 2), _dilate(x, 3)))
    sig = torch.empty(b).uniform_(0.3, 1.0, generator=g) * (torch.rand(b, generator=g) < 0.5)
    r = torch.arange(-2, 3, dtype=torch.float32)
    k = torch.exp(-(r[None] ** 2) / (2 * sig[:, None].clamp(min=1e-2) ** 2))
    k = (k / k.sum(1, keepdim=True)).to(x.device)
    xx = x.reshape(1, b, H, W)
    xx = F.conv2d(F.pad(xx, (2, 2, 0, 0)), k.view(b, 1, 1, 5), groups=b)
    xx = F.conv2d(F.pad(xx, (0, 0, 2, 2)), k.view(b, 1, 5, 1), groups=b)
    return xx.reshape(b, 1, H, W)


def _tensor(imgs: list[np.ndarray]):
    import torch

    return torch.tensor(np.stack(imgs)[:, None] / 255.0, dtype=torch.float32)


def _fit_predict(xtr, ytr, xte, seed: int, epochs: int, augment: bool = False) -> np.ndarray:
    """Train a fresh detector (1 = engine) and return its logits on xte. With `augment`, inputs are pen-1 rasters:
    training samples get `_augment`, test samples are dilated to pen 2."""
    import torch

    torch.manual_seed(seed)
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
            b = perm[k : k + 64]
            xb = _shift(xtr[b], int(torch.randint(-6, 7, (1,), generator=g))).to(dev)
            if augment:
                xb = _augment(xb, g)
            opt.zero_grad()
            lossf(m(xb).squeeze(1), ytr[b].to(dev)).backward()
            opt.step()
            sched.step()
    m.eval()
    with torch.no_grad():
        prep = (lambda t: _dilate(t, 2)) if augment else (lambda t: t)
        return torch.cat([m(prep(xte[k : k + 256].to(dev))).squeeze(1).cpu() for k in range(0, len(xte), 256)]).numpy()


def _train_eval(keep, seed: int, epochs: int):
    """Train a fresh detector on a seed-specific split; return (test ids, test logits [real..., engine...], acc)."""
    import torch

    n = len(keep)
    idx = np.random.RandomState(seed).permutation(n)
    n_te = n // 5
    te, tr = idx[:n_te], idx[n_te:]

    def xy(ids):
        x = _tensor([keep[i][0]["img"] for i in ids] + [keep[i][1]["img"] for i in ids])
        y = np.concatenate([np.zeros(len(ids)), np.ones(len(ids))])  # 1 = engine
        return x, torch.tensor(y, dtype=torch.float32)

    xtr, ytr = xy(tr)
    xte, yte = xy(te)
    s = _fit_predict(xtr, ytr, xte, seed, epochs)
    return te, s, float(((s > 0) == (yte.numpy() == 1)).mean())


def score(limit: int = 4000, epochs: int = 8, seed: int = 0, repeats: int = 3, diag: bool = True) -> dict:
    t0 = time.time()
    real = real_lines(limit=limit)
    synth = synth_lines(real, seed=seed)
    skipped: dict[str, int] = {}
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
    res = {
        "auc": round(float(np.mean(aucs)), 4),
        "auc_std": round(float(np.std(aucs)), 4),
        "acc": round(float(np.mean(accs)), 4),
        "pairs": n,
        "repeats": repeats,
        "skipped": skipped,
        "secs": None,
        "metrics": _gap_metrics(keep),
    }
    if diag:
        res["worst"] = str(_diag_sheet(keep, te, s[len(te) :]))
    res["secs"] = round(time.time() - t0, 1)
    return res


def _gap_metrics(keep) -> dict:
    """Interpretable gaps (real vs engine on the same text; ratios of ink height)."""
    en = [(r, sy) for r, sy in keep if r["kind"] == "en"]
    return {
        "log_aspect_real_over_engine": round(float(np.median([np.log(r["aspect"] / sy["aspect"]) for r, sy in keep])), 3),
        "en_core_real": round(float(np.median([_core_ratio(r["img"]) for r, _ in en])), 3) if en else None,
        "en_core_engine": round(float(np.median([_core_ratio(sy["img"]) for _, sy in en])), 3) if en else None,
    }


# ------------------------------------------------------------------ v2 protocol
CLEAN_LOG_ASPECT = 0.5  # |log(real/engine aspect)| below this = label and ink plausibly match (auc_clean)
_FRAC = re.compile(r"\\[dt]?frac")
_SCRIPT = re.compile(r"[_^]")
SLICES = {
    "en": lambda r: r["kind"] == "en",
    "math": lambda r: r["kind"] == "math",
    "mixed": lambda r: r["kind"] == "mixed",
    "frac": lambda r: bool(_FRAC.search(r["label_eff"])),
    "script": lambda r: bool(_SCRIPT.search(r["label_eff"])) and not _FRAC.search(r["label_eff"]),
}


def _in_test_fold(seed: int, line_id: str) -> bool:
    """Detector test fold (20%) keyed by (seed, line id): independent of which pairs a config skips."""
    return zlib.crc32(f"{seed}:{line_id}".encode()) % 5 == 0


def _auc_mask(sr: np.ndarray, se: np.ndarray, mask: np.ndarray, min_n: int = 10) -> float | None:
    if mask.sum() < min_n:
        return None
    return _auc(np.r_[np.zeros(mask.sum()), np.ones(mask.sum())], np.r_[sr[mask], se[mask]])


def _mean(vals: list, nd: int = 4) -> float | None:
    v = [x for x in vals if x is not None]
    return round(float(np.mean(v)), nd) if v else None


def score_v2(
    split: str = "all",
    seeds: int = 5,
    seed: int = 0,
    epochs: int = 8,
    pairs_file: str | Path | None = None,
    label_fix: bool = True,
    augment: bool = True,
    layout: float | None = None,
    diag_feats: bool = False,
    diag: bool = True,
) -> dict:
    """Fixed pair universe x `seeds` common-random-number seeds (seed .. seed+seeds-1). See module docstring.

    auc          mean over seeds of the held-out AUC on rendered pairs (auc_sd: SD across seeds, auc_sem = sd/sqrt(n))
    auc_pess     skips counted as detected: auc * (1 - skip_rate) + skip_rate (a config cannot win by failing lines)
    auc_clean    test pairs with |log aspect ratio| < CLEAN_LOG_ASPECT (label/ink mismatch floor removed)
    auc_by_kind  en / math / mixed / frac / script (script = has _ or ^, no \\frac) test slices
    """
    import torch

    t0 = time.time()
    pen = 1 if augment else PEN_PX
    rows, prep = universe(split, pairs_file, label_fix, pen)
    if not rows:
        raise ValueError("empty pair universe")
    seed_list = list(range(seed, seed + seeds))
    syn = synth_seeds(rows, seed_list, layout, pen, keep_polys=diag_feats)
    per, pooled = [], []
    for sd in seed_list:
        skipped: dict[str, int] = {}
        keep = []
        for r, (e, why) in zip(rows, syn[sd]):
            if e is not None and not (1 / MAX_ASPECT_RATIO <= r["aspect"] / e["aspect"] <= MAX_ASPECT_RATIO):
                e, why = None, "aspect_mismatch"
            if e is None:
                skipped[why] = skipped.get(why, 0) + 1
            else:
                keep.append((r, e))
        te = [p for p in keep if _in_test_fold(sd, p[0]["id"])]
        tr = [p for p in keep if not _in_test_fold(sd, p[0]["id"])]
        xtr = _tensor([r["img"] for r, _ in tr] + [e["img"] for _, e in tr])
        ytr = torch.tensor(np.r_[np.zeros(len(tr)), np.ones(len(tr))], dtype=torch.float32)
        logits = _fit_predict(xtr, ytr, _tensor([r["img"] for r, _ in te] + [e["img"] for _, e in te]), sd, epochs, augment)
        sr, se = logits[: len(te)], logits[len(te) :]
        log_asp = np.array([np.log(r["aspect"] / e["aspect"]) for r, e in te])
        auc = _auc_mask(sr, se, np.ones(len(te), bool), 1)
        skip_rate = sum(skipped.values()) / len(rows)
        per.append(
            {
                "auc": auc,
                "auc_pess": auc * (1 - skip_rate) + skip_rate,
                "auc_clean": _auc_mask(sr, se, np.abs(log_asp) < CLEAN_LOG_ASPECT),
                "by_kind": {k: _auc_mask(sr, se, np.array([f(r) for r, _ in te], bool)) for k, f in SLICES.items()},
                "acc": float(((np.r_[sr, se] > 0) == np.r_[np.zeros(len(te)), np.ones(len(te))]).mean()),
                "skip_rate": skip_rate,
                "skipped": skipped,
                "pairs": len(keep),
                "test_pairs": len(te),
                "clean_frac": float((np.abs(log_asp) < CLEAN_LOG_ASPECT).mean()),
            }
        )
        pooled += keep
    aucs = [p["auc"] for p in per]
    res = {
        "protocol": "v2",
        "auc": _mean(aucs),
        "auc_sd": round(float(np.std(aucs, ddof=1)), 4) if len(aucs) > 1 else None,
        "auc_sem": round(float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))), 4) if len(aucs) > 1 else None,
        "aucs": [round(a, 4) for a in aucs],
        "auc_pess": _mean([p["auc_pess"] for p in per]),
        "auc_clean": _mean([p["auc_clean"] for p in per]),
        "auc_by_kind": {k: _mean([p["by_kind"][k] for p in per]) for k in SLICES},
        "acc": _mean([p["acc"] for p in per]),
        "skip_rate": _mean([p["skip_rate"] for p in per]),
        "skipped": {k: round(float(np.mean([p["skipped"].get(k, 0) for p in per])), 1) for k in sorted({k for p in per for k in p["skipped"]})},
        "clean_frac": _mean([p["clean_frac"] for p in per], 3),
        "universe": len(rows),
        "universe_sha": hashlib.sha1("\n".join(r["id"] for r in rows).encode()).hexdigest()[:12],
        "pairs": _mean([p["pairs"] for p in per], 1),
        "test_pairs": _mean([p["test_pairs"] for p in per], 1),
        "n_by_kind": {k: sum(f(r) for r in rows) for k, f in SLICES.items()},
        "config": {
            "split": split,
            "pairs_file": str(pairs_file) if pairs_file else None,
            "seeds": seed_list,
            "epochs": epochs,
            "label_fix": label_fix,
            "augment": augment,
            "layout": layout,
            "knobs": engine_knobs.overrides(),
        },
        "label_prep": prep,
        "metrics": _gap_metrics(pooled),
        "secs": None,
    }
    if diag_feats:
        from notability_ai.handwriting.naturalness_feats import report

        res["feats"] = report(pooled)
    if diag:
        res["worst"] = str(_diag_sheet(te, np.arange(len(te)), se))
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
    (CACHE / "worst.txt").write_text("\n".join(f"{j}: {keep[te[t]][0]['label']}" for j, t in enumerate(top)), encoding="utf-8")
    return out
