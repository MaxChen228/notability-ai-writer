"""Variant confusability filter: glyph variants that read as another symbol are never drawn (knob `variant_filter`).

Every card variant (personal_card.json) and wild variant (wild_card.json) is read by three API-free readers:
  ocr       Apple Vision's text recognizer (macOS, offline, no language correction) reading each single Latin
            letter / digit variant inside OCR_CONTEXTS lines written by the engine (only the target glyph forced).
            A stranger reading the user's text: catches the user's G read as 'Y' in "Gauss", an n read as 'h'.
  canon     a CNN trained only on augmented font skeletons (matplotlib's DejaVu / STIX plus the macOS fonts present):
            a reader that knows every symbol's canonical shape but has never seen this hand (∇ read as D / U). It
            reads isolated shapes, so it is the stranger only for single symbols the OCR does not read (math, Greek).
  personal  a CNN trained on the user's card, cross-fitted (5 folds by variant index, so a variant is never judged by
            a model that saw it): a reader that knows this hand (a 1 that reads as the user's own l).
Decision, per symbol A and always relative to A's own variants, so a confusion inherent to the user's hand or to
the symbol (0 / O, comma / apostrophe, the user's G that no font reader recognises at all) excludes nothing:
  canon / personal  with c(v, B) = log P(B | v) - log P(A | v) (log-probabilities floored at LOGP_FLOOR) and
                    ref(A, B) = median of c(., B) over A's reference variants (the card's variants of A; for wild
                    variants the wild pool of A when it has >= WILD_REF_MIN of them): v is flagged if for some
                    B != A, c(v, B) > -vf_tau (B is a serious reading of v) and c(v, B) - ref(A, B) > vf_delta
                    (much more B-like than A's variants typically are).
  ocr               acc(v) = share of contexts in which v was read as A (OCR_EQUIV folds case twins and 1 / l / I);
                    flagged if acc(v) <= OCR_MAX_ACC and acc(v) <= vf_ocr_ratio * (mean of A's best 3), unless that
                    mean is < OCR_MIN_TOP (the recognizer cannot read A in this hand at all).
A flagged variant is excluded, but a symbol always keeps >= vf_min_keep variants (its least flagged ones).

Cache: data/penmark_card/variant_filter.npz holds the readers' outputs (not the decisions: those take ms from the
knobs), keyed by the content of personal_card.json (+ wild_card.json for the wild section) and VERSION; it is
rebuilt automatically when the card changes (`python -m notability_ai.handwriting.variant_filter build`, about 5 min: torch
on MPS + swiftc). Training on MPS is not bit-reproducible, so the cache file is the artifact the golden test pins.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import logging
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from notability_ai.handwriting import engine_knobs
from notability_ai.paths import OUTPUTS, VARIANT_FILTER

log = logging.getLogger(__name__)

VERSION = "vf-1"
LOGP_FLOOR = math.log(1e-3)  # below this a reader has no opinion; tail noise must not drive a decision
WILD_REF_MIN = 5
REF_MIN_WELL = 3
REF_WELL_LOGP = math.log(0.5)
OCR_MAX_ACC = 0.5
OCR_MIN_TOP = 0.3
# isolated (a math variable) and word-internal / word-initial (prose) positions; no context spells a real word with
# the target in it, so the recognizer cannot fill the glyph in from the word
OCR_CONTEXTS = ("a {X} b", "the {X} is", "We {X}ot it", "By {X}auss law", "let {X}n be", "and {X}x then", "{X}ood idea", "see {X}ame", "an {X}rea", "of {X}ar")
# shapes that are the same glyph up to size / context: reading one as the other is not a variant defect
OCR_EQUIV = [set("cC"), set("oO0"), set("sS"), set("uU"), set("vV"), set("wW"), set("xX"), set("zZ"), set("kK"), set("pP"), set("jJ"), set("yY"), set("1lI|")]
FOLDS = 5
OCR_SEEDS = 2  # renderings per context (the other glyphs of the line differ): 20 reads per variant
SWIFT_SRC = Path(__file__).with_name("vision_ocr.swift")
WORK = OUTPUTS / "_variant_filter"

_MPL_FONTS = ("DejaVuSans.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSerif.ttf", "DejaVuSerif-Italic.ttf", "STIXGeneral.ttf", "STIXGeneralItalic.ttf")
_SYS_FONTS = (
    "Supplemental/Bradley Hand Bold.ttf",
    "Supplemental/Chalkboard.ttc",
    "Supplemental/Comic Sans MS.ttf",
    "Supplemental/Arial.ttf",
    "Supplemental/Arial Unicode.ttf",
    "Supplemental/Georgia.ttf",
    "Supplemental/Verdana.ttf",
    "Supplemental/Trebuchet MS.ttf",
    "Supplemental/Courier New.ttf",
    "Supplemental/Tahoma.ttf",
    "Supplemental/Arial Italic.ttf",
    "Supplemental/Georgia Italic.ttf",
    "Supplemental/Times New Roman.ttf",
    "Supplemental/Times New Roman Italic.ttf",
    "Noteworthy.ttc",
    "MarkerFelt.ttc",
    "Apple Symbols.ttf",
)
RS = 32  # reader raster size (= wild_bank.RS)
_FONT_RS = 64  # font fill raster before thinning
_FONT_AUG = 30
CANON_TTA = 8


# ------------------------------------------------------------------ geometry
def _variant_points(v: dict) -> np.ndarray:
    """Dense ink points of a variant (any units, y down)."""
    from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense

    ps = [sample_bezier_stroke_dense(st, step_pt=0.3)[:, :2] for st in v["strokes"]]
    ps = [p for p in ps if len(p)]
    return np.concatenate(ps) if ps else np.zeros((1, 2))


def _thin(b: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a binary image (font fills -> one-pixel skeletons comparable with pen strokes)."""
    b = b.astype(np.uint8).copy()
    while True:
        changed = False
        for it in (0, 1):
            p = np.pad(b, 1)
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            cnt = sum(n)
            trans = sum(((n[k] == 0) & (n[(k + 1) % 8] == 1)).astype(np.int32) for k in range(8))
            if it == 0:
                c = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                c = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            m = (b == 1) & (cnt >= 2) & (cnt <= 6) & (trans == 1) & c
            if m.any():
                b[m] = 0
                changed = True
        if not changed:
            return b


def font_files() -> list[Path]:
    import matplotlib

    mpl = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    out = [mpl / f for f in _MPL_FONTS]
    out += [p for f in _SYS_FONTS if (p := Path("/System/Library/Fonts") / f).exists()]
    return [p for p in out if p.exists()]


def _font_points(sym: str, font: Path) -> np.ndarray | None:
    """Skeleton pixels (x, y down) of `sym` set in `font`; None if the font lacks a character."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.ft2font import FT2Font
    from matplotlib.path import Path as MPath
    from matplotlib.textpath import TextPath

    ft = FT2Font(str(font))
    if any(ft.get_char_index(ord(ch)) == 0 for ch in sym):
        return None
    tp = TextPath((0, 0), sym, size=200, prop=FontProperties(fname=str(font)))
    if not len(tp.vertices):
        return None
    lo, hi = tp.vertices.min(0), tp.vertices.max(0)
    sc = (_FONT_RS - 8) / max(float((hi - lo).max()), 1e-6)
    c = (lo + hi) / 2
    g = np.arange(_FONT_RS) + 0.5 - _FONT_RS / 2
    gx, gy = np.meshgrid(g, g)
    pts = np.c_[gx.ravel() / sc + c[0], -gy.ravel() / sc + c[1]]
    inside = np.zeros(len(pts), dtype=np.int32)
    for poly in tp.to_polygons():  # even-odd fill (counters of o, e, 8 ...)
        inside += MPath(poly).contains_points(pts)
    fill = (inside % 2 == 1).reshape(_FONT_RS, _FONT_RS)
    if fill.sum() < 3:
        return None
    sk = _thin(fill)
    yy, xx = np.nonzero(sk if sk.sum() >= 3 else fill)
    return np.c_[xx, yy].astype(np.float64)


def splat(pts: np.ndarray, rng: random.Random | None = None) -> np.ndarray:
    """Aspect-preserving RS x RS raster of a point cloud (pen strokes or a font skeleton); optional augmentation."""
    p = np.asarray(pts, dtype=np.float64)
    pen = 1.2
    if rng is not None:
        a = math.radians(rng.uniform(-10, 10))
        sh = rng.uniform(-0.3, 0.3)
        sx, sy = math.exp(rng.uniform(-0.2, 0.2)), math.exp(rng.uniform(-0.2, 0.2))
        m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[sx, sh], [0, sy]])
        p = (p - p.mean(0)) @ m.T
        pen = rng.uniform(0.8, 1.8)
    lo, hi = p.min(0), p.max(0)
    q = (p - (lo + hi) / 2) * ((RS - 6) / max(float((hi - lo).max()), 1e-3)) + RS / 2
    g = np.arange(RS) + 0.5
    dx = (g[None, :] - q[:, 0:1]) ** 2
    dy = (g[None, :] - q[:, 1:2]) ** 2
    d2 = np.full((RS, RS), 1e9)
    for b in range(0, len(q), 256):
        d2 = np.minimum(d2, (dy[b : b + 256, :, None] + dx[b : b + 256, None, :]).min(0))
    return np.clip(1.5 - np.sqrt(d2) / pen, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ readers
def _canon_reader(classes: list[str], seed: int = 0):
    """CNN over augmented font skeletons of every class (no user ink)."""
    from notability_ai.handwriting import wild_bank as W

    rng = random.Random(seed)
    fonts = font_files()
    X, y = [], []
    for ci, sym in enumerate(classes):
        for f in fonts:
            p = _font_points(sym, f)
            if p is None:
                continue
            for _ in range(_FONT_AUG):
                X.append(splat(p, rng))
                y.append(ci)
    log.info("canon reader: %d font rasters, %d fonts", len(y), len(fonts))
    X = np.stack(X)
    return W._fit_classifier(X, np.zeros((len(X), 4), np.float32), np.array(y), len(classes), epochs=10, seed=seed), [f.name for f in fonts]


def _canon_logp(net, variants: list[dict], tta: int = CANON_TTA, seed: int = 0) -> np.ndarray:
    """Mean probability over the clean raster and `tta` augmented ones: the stranger's reading of the shape, not of
    one rasterisation of it (a single raster makes this weak reader flip on small details)."""
    from notability_ai.handwriting import wild_bank as W

    rng = random.Random(seed)
    P = np.zeros((len(variants), 0))
    for a in range(tta + 1):
        X = np.stack([splat(_variant_points(v), rng if a else None) for v in variants])
        p = W._predict(net, X, np.zeros((len(X), 4), np.float32))
        P = p if a == 0 else P + p
    return np.log(np.maximum(P / (tta + 1), 1e-12))


def _personal_inputs(variants: list[dict], xh: float, aug: int, rng: random.Random | None) -> tuple[np.ndarray, np.ndarray]:
    from notability_ai.handwriting import wild_bank as W

    X = np.zeros((len(variants), aug, RS, RS), np.float32)
    Z = np.zeros((len(variants), aug, 4), np.float32)
    for i, v in enumerate(variants):
        pl = W._variant_polys(v)
        for a in range(aug):
            r = rng if (a and rng is not None) else None
            X[i, a] = W._raster(pl, r)
            Z[i, a] = W._scalars(pl, xh) + np.float32(r.gauss(0, 0.05) if r else 0.0)
    return X, Z


def _train_personal(card: dict, classes: list[str], aug: int = 12, seed: int = 0) -> list:
    """Fold models of the personal reader: model f never sees the card variants with index % FOLDS == f."""
    from notability_ai.handwriting import wild_bank as W

    ci = {c: i for i, c in enumerate(classes)}
    vs = [(s, k, v) for s in classes for k, v in enumerate(card["symbols"][s])]
    X, Z = _personal_inputs([v for _, _, v in vs], float(card["x_height_guide"]), aug, random.Random(seed))
    y = np.array([ci[s] for s, _, _ in vs])
    fold = np.array([k % FOLDS for _, k, _ in vs])
    nets = []
    for f in range(FOLDS):
        tr = fold != f
        nets.append(W._fit_classifier(X[tr].reshape(-1, RS, RS), Z[tr].reshape(-1, 4), np.repeat(y[tr], aug), len(classes), epochs=10, seed=seed + f))
        log.info("personal reader fold %d/%d trained", f + 1, FOLDS)
    return nets


def _crossfit_logp(nets: list, card: dict, classes: list[str]) -> np.ndarray:
    """Personal-reader log-probabilities of every card variant, each from the fold model that never saw it."""
    from notability_ai.handwriting import wild_bank as W

    vs = [(k, v) for s in classes for k, v in enumerate(card["symbols"][s])]
    X, Z = _personal_inputs([v for _, v in vs], float(card["x_height_guide"]), 1, None)
    fold = np.array([k % FOLDS for k, _ in vs])
    logp = np.zeros((len(vs), len(classes)))
    for f, net in enumerate(nets):
        te = fold == f
        logp[te] = np.log(np.maximum(W._predict(net, X[te, 0], Z[te, 0]), 1e-12))
    return logp


def _personal_logp(nets: list, variants: list[dict], xh: float) -> np.ndarray:
    """Fold-ensemble log-probabilities of variants no fold model was trained on (wild ink)."""
    from notability_ai.handwriting import wild_bank as W

    X, Z = _personal_inputs(variants, xh, 1, None)
    P = np.mean([W._predict(n, X[:, 0], Z[:, 0]) for n in nets], axis=0)
    return np.log(np.maximum(P, 1e-12))


def _ocr_binary() -> Path:
    """Compile vision_ocr.swift once per source version (macOS + swiftc required)."""
    src = SWIFT_SRC.read_bytes()
    exe = WORK / f"vision_ocr_{hashlib.sha1(src).hexdigest()[:10]}"
    if exe.exists():
        return exe
    swiftc = shutil.which("swiftc")
    if sys.platform != "darwin" or swiftc is None:
        raise RuntimeError("variant_filter's OCR reader needs macOS with swiftc (Xcode command line tools); install them, or set knob variant_filter='off'")
    WORK.mkdir(parents=True, exist_ok=True)
    subprocess.run([swiftc, "-O", str(SWIFT_SRC), "-o", str(exe)], check=True, capture_output=True)
    return exe


def ocr_read_at(expected: str, got: str, i: int) -> str:
    """What the OCR text `got` has where `expected` has its character i ('' = dropped)."""
    sm = difflib.SequenceMatcher(None, expected, got, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if a0 <= i < a1:
            if op == "equal":
                return got[b0 + i - a0]
            if op == "replace":
                return got[b0 + i - a0] if (b1 - b0) == (a1 - a0) else got[b0:b1]
            return ""
    return ""


def ocr_match(read: str, sym: str) -> bool:
    return read == sym or any(read in g and sym in g for g in OCR_EQUIV)


def ocr_symbol(sym: str) -> bool:
    return len(sym) == 1 and sym.isascii() and sym.isalnum()


def _ocr_reader(card_path: Path, variants: list[tuple[str, dict]]) -> tuple[np.ndarray, list[str]]:
    """Share of OCR_CONTEXTS in which each (Latin letter / digit) variant is read as its symbol, and its commonest
    misreading; NaN / '' for other symbols. Lines are written by the engine with only the target variant forced."""
    from PIL import Image

    from notability_ai.handwriting import fidelity as F
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank

    exe = _ocr_binary()
    jobs: list[tuple[int, str, int, Path]] = []
    with engine_knobs.use(replace(engine_knobs.DEFAULT, variant_filter="off")), tempfile.TemporaryDirectory() as tmp:
        bank = LosslessPersonalBank(str(card_path), seed=0)
        pick = bank.pick_size_matched
        for j, (sym, v) in enumerate(variants):
            if not ocr_symbol(sym):
                continue
            bank.pick_size_matched = lambda key, th, fs=None, sym=sym, v=v: v if key == sym else pick(key, th, fs)
            for c, (ctx, seed) in enumerate((ctx, seed) for seed in range(OCR_SEEDS) for ctx in OCR_CONTEXTS):
                text = ctx.replace("{X}", sym)
                sts, _ = F.render_strokes("\\text{" + text + "}", f"vf{seed}:{v.get('id')}:{ctx}", bank)
                if not sts:
                    continue
                im = F.line_image(F.stroke_polys(sts))
                im = im.resize((max(1, round(im.width * 70 / im.height)), 70))
                page = Image.new("L", (im.width + 40, 110), 255)
                page.paste(im, (20, 20))
                p = Path(tmp) / f"{j}_{c}.png"
                page.save(p)
                jobs.append((j, text, ctx.index("{X}"), p))
        bank.pick_size_matched = pick
        out = subprocess.run([str(exe)], input="\n".join(str(p) for *_, p in jobs) + "\n", capture_output=True, text=True, check=True).stdout
    got = dict(line.split("\t", 1) for line in out.splitlines() if "\t" in line)
    hits = np.zeros(len(variants))
    seen = np.zeros(len(variants))
    miss: list[Counter] = [Counter() for _ in variants]
    for j, text, i, p in jobs:
        r = ocr_read_at(text, got.get(str(p), ""), i)
        seen[j] += 1
        if ocr_match(r, variants[j][0]):
            hits[j] += 1
        else:
            miss[j][r] += 1
    acc = np.where(seen > 0, hits / np.maximum(seen, 1), np.nan)
    return acc, [m.most_common(1)[0][0] if m else "" for m in miss]


# ------------------------------------------------------------------ cache
def _sha(*paths: Path) -> str:
    h = hashlib.sha1(VERSION.encode())
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _save(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _load(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _readers(card_path: Path) -> tuple[Any, list, list[str]]:
    """canon + personal fold models of this card: loaded from WORK, else trained (minutes) and saved there."""
    import torch

    from notability_ai.handwriting import wild_bank as W

    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    classes = list(card["symbols"])
    mp = WORK / f"readers_{_sha(Path(card_path))}.pt"
    if mp.exists():
        st = torch.load(mp, map_location="cpu")
        net_cls = W._classifier()
        nets = []
        for sd in [st["canon"], *st["personal"]]:
            n = net_cls(len(classes))
            n.load_state_dict(sd)
            nets.append(n.to(W._device()).eval())
        return nets[0], nets[1:], list(st.get("fonts", []))
    canon, fonts = _canon_reader(classes)
    nets = _train_personal(card, classes)
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = mp.with_suffix(".tmp")
    torch.save({"canon": canon.state_dict(), "personal": [n.state_dict() for n in nets], "classes": classes, "fonts": fonts}, tmp)
    tmp.replace(mp)
    return canon, nets, fonts


def build_card(card_path: Path, cache: Path = VARIANT_FILTER) -> dict[str, np.ndarray]:
    """Run the three readers over every card variant into `cache`."""
    t0 = time.time()
    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    classes = list(card["symbols"])
    canon, nets, fonts = _readers(Path(card_path))
    flat = [(s, v) for s in classes for v in card["symbols"][s]]
    lc = _canon_logp(canon, [v for _, v in flat])
    lu = _crossfit_logp(nets, card, classes)
    acc, misread = _ocr_reader(Path(card_path), flat)
    arrays = {
        "version": np.array(VERSION),
        "card_key": np.array(_sha(Path(card_path))),
        "classes": np.array(classes),
        "fonts": np.array(fonts),
        "card_ids": np.array([str(v.get("id", "")) for _, v in flat]),
        "card_labels": np.array([s for s, _ in flat]),
        "card_lc": np.maximum(lc, LOGP_FLOOR).astype(np.float16),
        "card_lu": np.maximum(lu, LOGP_FLOOR).astype(np.float16),
        "card_ocr": acc.astype(np.float32),
        "card_ocr_read": np.array(misread),
    }
    _save(cache, arrays)
    log.info("variant filter card readers done in %.0fs -> %s", time.time() - t0, cache)
    return arrays


def wild_cache(card_path: Path, wild_path: Path) -> Path:
    """Wild sections are cheap to regenerate (no training) and one per wild card: they live in outputs/."""
    return WORK / f"wild_{_sha(Path(card_path), Path(wild_path))}.npz"


def build_wild(card_path: Path, wild_path: Path) -> dict[str, np.ndarray]:
    """canon + personal (fold ensemble) readers over the wild card; no OCR (pools too large to render)."""
    from notability_ai.handwriting import wild_bank as W

    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    canon, nets, _ = _readers(Path(card_path))
    flat = [(s, v) for s, vs in W.load_symbols(wild_path).items() if s in card["symbols"] for v in vs]
    lc = _canon_logp(canon, [v for _, v in flat]) if flat else np.zeros((0, len(card["symbols"])))
    lu = _personal_logp(nets, [v for _, v in flat], float(card["x_height_guide"])) if flat else lc
    arrays = {
        "wild_ids": np.array([str(v["id"]) for _, v in flat]),
        "wild_labels": np.array([s for s, _ in flat]),
        "wild_lc": np.maximum(lc, LOGP_FLOOR).astype(np.float16),
        "wild_lu": np.maximum(lu, LOGP_FLOOR).astype(np.float16),
    }
    _save(wild_cache(card_path, wild_path), arrays)
    return arrays


_MEM: dict[str, dict[str, np.ndarray]] = {}


def card_scores(card_path: Path, cache: Path = VARIANT_FILTER) -> dict[str, np.ndarray]:
    key = _sha(Path(card_path))
    a = _MEM.get(str(cache))
    if a is None or str(a.get("card_key", "")) != key:
        a = _load(cache)
        if str(a.get("card_key", "")) != key:
            log.warning("variant filter cache %s is missing or stale for this card: rebuilding (a few minutes)", cache)
            a = build_card(card_path, cache)
        _MEM[str(cache)] = a
    return a


def wild_scores(card_path: Path, wild_path: Path) -> dict[str, np.ndarray]:
    p = wild_cache(card_path, wild_path)
    if str(p) not in _MEM:
        _MEM[str(p)] = _load(p) or build_wild(card_path, wild_path)
    return _MEM[str(p)]


# ------------------------------------------------------------------ decision
def _reader_flags(
    L: np.ndarray, labels: np.ndarray, a_idx: np.ndarray, ref: dict[str, np.ndarray], tau: float, delta: float, multi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per variant: flagged?, severity (max over B of c - ref - delta among serious readings) and that B (index)."""
    n = len(labels)
    flag = np.zeros(n, bool)
    sev = np.full(n, -np.inf)
    conf = np.full(n, -1)
    L = np.maximum(L.astype(np.float64), LOGP_FLOOR)
    for sym in np.unique(labels):
        idx = np.nonzero(labels == sym)[0]
        a = a_idx[idx[0]]
        if a < 0:
            continue
        C = L[idx] - L[idx, a][:, None]
        R = ref[sym]
        well = R[L[R, a] >= REF_WELL_LOGP]  # the reference variants this reader reads confidently as sym ...
        R = well if len(well) >= REF_MIN_WELL else R  # ... else all of them (sym is a hard read for this reader)
        cref = np.median(L[R] - L[R, a][:, None], axis=0)
        over = C - cref - delta
        over[:, a] = -np.inf
        if len(sym) == 1:  # one glyph is never misread as a multi-letter ligature (at, ed) in running text
            over[:, multi] = -np.inf
        over[C <= -tau] = -np.inf
        j = over.argmax(1)
        s = over[np.arange(len(idx)), j]
        flag[idx], sev[idx], conf[idx] = s > 0, s, np.where(np.isfinite(s), j, -1)
    return flag, sev, conf


def _ocr_flags(acc: np.ndarray, labels: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    flag = np.zeros(len(acc), bool)
    sev = np.full(len(acc), -np.inf)
    for sym in np.unique(labels):
        idx = np.nonzero(labels == sym)[0]
        a = acc[idx]
        if np.isnan(a).all():
            continue
        top = float(np.mean(np.sort(a[~np.isnan(a)])[-3:]))
        if top < OCR_MIN_TOP:  # the recognizer cannot read this symbol in the user's hand at all: no opinion
            continue
        s = np.where(np.isnan(a), -np.inf, ratio * top - a)  # > 0: read at most `ratio` as often as the best
        flag[idx] = (s > -1e-9) & (a <= OCR_MAX_ACC + 1e-9)
        sev[idx] = s
    return flag, sev


def decide(
    labels: np.ndarray,
    classes: list[str],
    readers: list[np.ndarray],
    ocr: np.ndarray | None,
    ref: dict[str, np.ndarray] | None,
    tau: float,
    delta: float,
    ocr_ratio: float,
    min_keep: int,
    ocr_read: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Excluded mask over the variants (labels[i] = symbol) and one reason dict per excluded variant.

    readers: (N, S) log-probability matrices over `classes`; ref[sym] = row indices (into the same matrices) of the
    reference variants of sym (default: the variants themselves)."""
    labels = np.asarray(labels)
    ci = {c: i for i, c in enumerate(classes)}
    a_idx = np.array([ci.get(s, -1) for s in labels])
    multi = np.array([len(c) > 1 for c in classes])
    ref = ref or {s: np.nonzero(labels == s)[0] for s in np.unique(labels)}
    flags, sevs, why = [], [], []
    for name, L in zip(("canon", "personal"), readers):
        f, s, c = _reader_flags(L, labels, a_idx, ref, tau, delta, multi)
        if name == "canon":  # isolated-shape reader: not for words (sin, the) nor where the in-context OCR reads
            f = f & np.array([len(s) == 1 for s in labels]) & (np.isnan(ocr) if ocr is not None else True)
        flags.append(f)
        sevs.append(np.where(np.isfinite(s), s, -1e9))
        why.append((name, c))
    if ocr is not None:
        f, s = _ocr_flags(ocr, labels, ocr_ratio)
        flags.append(f)
        sevs.append(np.where(np.isfinite(s), s, -1e9))
    F = np.stack(flags, 1)
    S = np.stack(sevs, 1)
    ex = F.any(1)
    nflag = F.sum(1)
    badness = nflag * 1e3 + np.where(F, S, 0).sum(1)
    for sym in np.unique(labels):
        idx = np.nonzero(labels == sym)[0]
        keep = int((~ex[idx]).sum())
        need = min(min_keep, len(idx)) - keep
        if need > 0:
            back = idx[ex[idx]][np.argsort(badness[idx[ex[idx]]], kind="stable")][:need]
            ex[back] = False
    reasons = []
    for i in np.nonzero(ex)[0]:
        r: dict[str, Any] = {"i": int(i), "sym": str(labels[i])}
        for k, (name, c) in enumerate(why):
            if F[i, k]:
                r[name] = {"as": classes[c[i]], "excess": round(float(S[i, k]), 2)}
        if ocr is not None and F[i, -1]:
            r["ocr"] = {"acc": round(float(ocr[i]), 2), "as": str(ocr_read[i]) if ocr_read is not None else ""}
        reasons.append(r)
    return ex, reasons


def params(kn: engine_knobs.Knobs) -> tuple:
    return (kn.vf_tau, kn.vf_delta, kn.vf_ocr_ratio, kn.vf_min_keep)


_DECISIONS: dict[tuple, tuple[frozenset[str], list[dict]]] = {}


def card_decision(card_path: Path, kn: engine_knobs.Knobs | None = None, cache: Path = VARIANT_FILTER) -> tuple[frozenset[str], list[dict]]:
    kn = kn or engine_knobs.current()
    a = card_scores(card_path, cache)
    ck = ("card", str(a["card_key"]), params(kn))
    if ck not in _DECISIONS:
        labels = a["card_labels"]
        ex, why = decide(
            labels,
            list(a["classes"]),
            [a["card_lc"], a["card_lu"]],
            a["card_ocr"],
            None,
            kn.vf_tau,
            kn.vf_delta,
            kn.vf_ocr_ratio,
            kn.vf_min_keep,
            a["card_ocr_read"],
        )
        for r in why:
            r["id"] = str(a["card_ids"][r["i"]])
        _DECISIONS[ck] = (frozenset(a["card_ids"][ex].tolist()), why)
    return _DECISIONS[ck]


def wild_decision(card_path: Path, wild_path: Path, kn: engine_knobs.Knobs | None = None, cache: Path = VARIANT_FILTER) -> tuple[frozenset[str], list[dict]]:
    """Wild variants are judged against their own wild pool (fast in-line ink reads less clearly than the card)."""
    kn = kn or engine_knobs.current()
    c = card_scores(card_path, cache)
    w = wild_scores(card_path, wild_path)
    ck = ("wild", str(wild_cache(card_path, wild_path)), params(kn))
    if ck not in _DECISIONS:
        n = len(w["wild_labels"])
        labels = np.concatenate([w["wild_labels"], c["card_labels"]])
        Lc = np.concatenate([w["wild_lc"], c["card_lc"]])
        Lu = np.concatenate([w["wild_lu"], c["card_lu"]])
        ref = {}
        for s in np.unique(w["wild_labels"]):
            idx = np.nonzero(w["wild_labels"] == s)[0]
            ref[s] = idx if len(idx) >= WILD_REF_MIN else n + np.nonzero(c["card_labels"] == s)[0]
        ex, why = decide(labels[:n], list(c["classes"]), [Lc, Lu], None, ref, kn.vf_tau, kn.vf_delta, kn.vf_ocr_ratio, kn.vf_min_keep)
        for r in why:
            r["id"] = str(w["wild_ids"][r["i"]])
        _DECISIONS[ck] = (frozenset(w["wild_ids"][ex].tolist()), why)
    return _DECISIONS[ck]


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    from notability_ai.paths import CARD, WILD_CARD

    ap = argparse.ArgumentParser(prog="python -m notability_ai.handwriting.variant_filter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="(re)run the readers over the card (and the wild card) into the cache")
    b.add_argument("--no-wild", action="store_true")
    sub.add_parser("report", help="excluded variants per symbol under the current knobs (JSON)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.cmd == "build":
        _MEM[str(VARIANT_FILTER)] = build_card(CARD)
        if not a.no_wild and WILD_CARD.exists():
            _MEM[str(wild_cache(CARD, WILD_CARD))] = build_wild(CARD, WILD_CARD)
        a.cmd = "report"
    ex, why = card_decision(CARD)
    out: dict[str, Any] = {"cache": str(VARIANT_FILTER), "card_excluded": len(ex), "card": why}
    if WILD_CARD.exists():
        wex, wwhy = wild_decision(CARD, WILD_CARD)
        out |= {"wild_excluded": len(wex), "wild_by_symbol": dict(Counter(r["sym"] for r in wwhy).most_common())}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
