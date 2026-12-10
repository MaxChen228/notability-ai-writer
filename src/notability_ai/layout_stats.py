"""Layout bank: the user's real glyph placement statistics, by context, with hierarchical backoff.

Input: data/layout_fit/fits.jsonl (layout_fit: user's ink box `real_box` per glyph unit, `unit_ok` units only).
Everything is measured in the line's own x-height (robust: median over letters/digits of ink height divided by
that symbol class's ideal height ratio), so lines written at different zoom levels are comparable.

Quantities (engine twin measured the same way from `eng_box`, for "where and how much" reports):
  size        glyph ink height / x-height                        context: symbol
  size_corr   log(user size / engine size) for the same glyph    context: symbol  (generalises to unseen symbols:
              the card already fixes each symbol's own proportions; the user's correction is shared by its class)
  gap         ink-to-ink horizontal gap between neighbours       context: (prev, cur)  [+ '|sp' for prose spaces]
  script_dx   gap from base to super/subscript                   context: (rel, base, script)
  script_dy   script centre relative to base bottom              context: (rel, base, script)
  script_size script height / base height                        context: (rel, base, script)

Context keys back off  exact symbols -> subclasses -> TeX-like atom classes -> '*'.  Estimates shrink toward
the parent by n/(n+K), so rare contexts borrow strength and unseen symbols inherit their class's habits.
Samples (<= MAX_SAMPLES per key) are stored so generation can resample the user's real values.
"""
from __future__ import annotations

import json
import random
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .route1_bank import IDEAL_HEIGHT_RATIO, TALL_OPS, _classify_symbol

ROOT = Path(__file__).resolve().parents[2]
FITS = ROOT / "data" / "layout_fit" / "fits.jsonl"
BANK = ROOT / "data" / "layout_fit" / "layout_bank.json"
K = 10.0               # shrinkage strength (pseudo-count of the parent level)
MAX_SAMPLES = 256
MIN_XH_UNITS = 3       # letters/digits needed to estimate a line's x-height
FLAT = 0.35           # glyph ink h/w below this: size measured by width (height of a stroke is noise)
SPACE_XH = 0.45        # prose: engine gap above this (in engine x-heights) = a word space

REL = {"=", "⇒", "⇔", "→", "≤", "≥", "≠", "<", ">", "≈", "≡", "∝", "∈", "∉", "⊂", "⊆", "∪", "∩", "≪", "≫",
       "≻", "≺", "⪰", "⪯", "≅", "≃", "⊥", "∥", "~"}
BIN = {"+", "-", "±", "−", "×", "·", "⋅", "⊗", "⊕", "∖", "∘", "⋆", "∧", "⌣", "*", "/"}
OPEN, CLOSE, PUNCT = set("([{"), set(")]}"), set(",;:.!?")
GREEK_UP = set("ΓΔΘΛΞΠΣΦΨΩ")
GREEK_LO = set("αβγδεζηθικλμνξπρστυφχψωϵϑϕ")
ACCENTS = {"\u20d7", "^", "¯", "˙", "¨", "~", "ˆ", "˜"}
NO_RELATION = {"struct", "accent"}  # fraction bars, radicals, tall delimiters, accents: not modelled as neighbours
LETTER_SUBS = {"lower", "lower_asc", "lower_desc", "upper", "digit", "greek"}


# ------------------------------------------------------------------ classes
def subclass(sym: str) -> str:
    if sym == "_struct" or sym.startswith("tall") or sym == "√":
        return "struct"
    if len(sym) > 1:
        return "word" if sym.isalpha() else "other"
    if sym.isdigit():
        return "digit"
    if sym in REL:
        return "rel"
    if sym in BIN:
        return "bin"
    if sym in TALL_OPS:
        return "bigop"
    if sym in OPEN:
        return "open"
    if sym in CLOSE:
        return "close"
    if sym in PUNCT:
        return "punct"
    if sym in ("'", "′"):
        return "prime"
    if sym in ("|", "‖"):
        return "bar"
    if sym in ACCENTS:
        return "accent"
    if sym in GREEK_UP or (sym.isalpha() and sym.isupper()):
        return "upper"
    if sym in GREEK_LO:
        return "greek"
    if sym.isalpha():
        cls = _classify_symbol(sym)
        return {"x_height": "lower", "descender": "lower_desc", "full_descender": "lower_desc"}.get(cls, "lower_asc")
    return "other"


ATOM = {"lower": "ord", "lower_asc": "ord", "lower_desc": "ord", "upper": "ord", "digit": "ord", "greek": "ord",
        "word": "ord", "bar": "ord", "other": "ord", "rel": "rel", "bin": "bin", "bigop": "op", "open": "open",
        "close": "close", "punct": "punct", "prime": "prime", "struct": "struct", "accent": "accent"}


def chain(syms: Tuple[str, ...], tag: str = "") -> List[str]:
    """Context keys from most to least specific for a tuple of symbols (+ optional tag such as '|sp')."""
    subs = tuple(subclass(s) for s in syms)
    atoms = tuple(ATOM[s] for s in subs)
    return ["s:" + "\x1f".join(syms) + tag, "c:" + "\x1f".join(subs) + tag, "a:" + "\x1f".join(atoms) + tag, "*" + tag]


# ------------------------------------------------------------------ per-line geometry
def _h(b) -> float:
    return b[3] - b[1]


def _w(b) -> float:
    return b[2] - b[0]


def _xh(units: List[dict], box: str) -> Optional[float]:
    est = []
    for u in units:
        if subclass(u["sym"]) in LETTER_SUBS - {"word"} and u[box] is not None:
            ratio = IDEAL_HEIGHT_RATIO.get(_classify_symbol(u["sym"]), 1.0)
            est.append(_h(u[box]) / ratio)
    return float(np.median(est)) if len(est) >= MIN_XH_UNITS else None


def _relations(units: List[dict]) -> Iterable[Tuple[str, dict, dict]]:
    """(relation, prev, cur) from engine geometry: 'hz' neighbours on one level, 'sup'/'sub' scripts."""
    for j, u in enumerate(units):
        if subclass(u["sym"]) in NO_RELATION:
            continue
        ue = u["eng_box"]
        for p in reversed(units[max(0, j - 3):j]):
            if subclass(p["sym"]) in NO_RELATION:
                continue
            pe = p["eng_box"]
            if (ue[0] + ue[2]) / 2 <= (pe[0] + pe[2]) / 2:
                continue
            ov = min(ue[3], pe[3]) - max(ue[1], pe[1])
            small = min(_h(ue), _h(pe))
            ucy, pcy = (ue[1] + ue[3]) / 2, (pe[1] + pe[3]) / 2
            if _h(ue) < 0.8 * _h(pe) and ue[0] - pe[2] < 0.6 * _h(pe):
                if ucy < pcy - 0.25 * _h(pe):
                    yield "sup", p, u
                    break
                if ucy > pcy + 0.25 * _h(pe):
                    yield "sub", p, u
                    break
            if small > 0 and ov >= 0.5 * small:
                yield "hz", p, u
                break


def samples_from_line(rec: dict) -> Dict[str, List[Tuple[List[str], float, float]]]:
    """quantity -> [(context chain, real value, engine value)] for one fitted line."""
    out: Dict[str, List[Tuple[List[str], float, float]]] = {}
    units = rec["units"]
    good = [u for u in units if u["unit_ok"]]
    xr, xe = _xh(good, "real_box"), _xh(good, "eng_box")
    if not xr or not xe:
        return out

    def add(q, ctx, rv, ev):
        out.setdefault(q, []).append((ctx, float(rv), float(ev)))

    for u in good:
        if subclass(u["sym"]) not in ("word", "struct", "accent"):
            dim = _h if _h(u["eng_box"]) >= FLAT * _w(u["eng_box"]) else _w  # flat glyphs (−, bars): width
            rs, es = dim(u["real_box"]) / xr, dim(u["eng_box"]) / xe
            add("size", chain((u["sym"],)), rs, es)
            if rs > 0 and es > 0:
                add("size_corr", chain((u["sym"],)), np.log(rs / es), 0.0)
    for rel, p, u in _relations(units):
        if not (p["unit_ok"] and u["unit_ok"]):
            continue
        pr, ur, pe, ue = p["real_box"], u["real_box"], p["eng_box"], u["eng_box"]
        eng_gap = (ue[0] - pe[2]) / xe
        if rel == "hz":
            tag = "|sp" if rec["kind"] == "en" and eng_gap > SPACE_XH else ""
            add("gap", chain((p["sym"], u["sym"]), tag), (ur[0] - pr[2]) / xr, eng_gap)
        else:
            ctx = [f"{rel}|{k}" for k in chain((p["sym"], u["sym"]))]
            add("script_dx", ctx, (ur[0] - pr[2]) / xr, eng_gap)
            add("script_dy", ctx, ((ur[1] + ur[3]) / 2 - pr[3]) / xr, ((ue[1] + ue[3]) / 2 - pe[3]) / xe)
            add("script_size", ctx, _h(ur) / max(_h(pr), 1e-3), _h(ue) / max(_h(pe), 1e-3))
    return out


# ------------------------------------------------------------------ bank
class LayoutBank:
    def __init__(self, data: Dict[str, Dict[str, dict]]):
        self.data = data

    @classmethod
    def build(cls, recs: Iterable[dict], seed: int = 0) -> "LayoutBank":
        acc: Dict[str, Dict[str, List[float]]] = {}
        eng: Dict[str, Dict[str, List[float]]] = {}
        for rec in recs:
            for q, items in samples_from_line(rec).items():
                for ctx, rv, ev in items:
                    for key in ctx:
                        acc.setdefault(q, {}).setdefault(key, []).append(rv)
                        eng.setdefault(q, {}).setdefault(key, []).append(ev)
        rnd = random.Random(seed)
        data: Dict[str, Dict[str, dict]] = {}
        for q, keys in acc.items():
            data[q] = {}
            for key, v in keys.items():
                a = np.asarray(v)
                med = float(np.median(a))
                data[q][key] = {"n": len(a), "med": round(med, 4), "mad": round(float(np.median(np.abs(a - med))), 4),
                                "eng_med": round(float(np.median(eng[q][key])), 4),
                                "samples": [round(x, 3) for x in (rnd.sample(v, MAX_SAMPLES) if len(v) > MAX_SAMPLES else v)]}
        return cls(data)

    def estimate(self, q: str, ctx: List[str]) -> Tuple[Optional[float], str]:
        """Shrinkage median along the backoff chain; returns (value, most specific level that had data)."""
        table = self.data.get(q, {})
        est, used = None, "none"
        for key in reversed(ctx):  # general -> specific
            e = table.get(key)
            if e is None:
                continue
            est = e["med"] if est is None else (e["n"] * e["med"] + K * est) / (e["n"] + K)
            used = key.split(":")[0] if ":" in key else key
        return est, used

    def sample(self, q: str, ctx: List[str], rng: random.Random) -> Optional[float]:
        """Draw one of the user's real values: own samples w.p. n/(n+K), else defer to the parent level."""
        table = self.data.get(q, {})
        for key in ctx:
            e = table.get(key)
            if e and rng.random() < e["n"] / (e["n"] + K):
                return rng.choice(e["samples"])
        e = table.get(ctx[-1])
        return rng.choice(e["samples"]) if e else None

    def save(self, path: Path = BANK) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = BANK) -> "LayoutBank":
        return cls(json.loads(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ validation + report
def _split(rec_id: str) -> bool:
    return zlib.crc32(rec_id.encode()) % 5 == 0  # deterministic 20% held-out lines


def validate(recs: List[dict], min_group: int = 20) -> Dict:
    """Held-out lines (20%, by id hash). Per quantity:
    bias_*: n-weighted mean over class-level contexts of |held-out user median - prediction| (what generation needs);
    mae_*:  per-sample median absolute error (bounded below by the user's own natural variation)."""
    train = LayoutBank.build(r for r in recs if not _split(r["id"]))
    res = {}
    for q in ("size", "size_corr", "gap", "script_dx", "script_dy", "script_size"):
        groups: Dict[str, List[Tuple[float, float, float]]] = {}
        levels: Dict[str, int] = {}
        for r in recs:
            if not _split(r["id"]):
                continue
            for ctx, rv, ev in samples_from_line(r).get(q, []):
                est, used = train.estimate(q, ctx)
                if est is None:
                    continue
                groups.setdefault(ctx[1], []).append((rv, ev, est))
                levels[used] = levels.get(used, 0) + 1
        if not groups:
            continue
        allv = np.array([v for g in groups.values() for v in g])
        bias_e = bias_b = tot = 0.0
        for g in groups.values():
            if len(g) < min_group:
                continue
            a_ = np.array(g)
            real_med = np.median(a_[:, 0])
            bias_e += len(g) * abs(real_med - np.median(a_[:, 1]))
            bias_b += len(g) * abs(real_med - np.median(a_[:, 2]))
            tot += len(g)
        res[q] = {"n": len(allv), "bias_engine": round(bias_e / tot, 3) if tot else None,
                  "bias_bank": round(bias_b / tot, 3) if tot else None,
                  "mae_engine": round(float(np.median(np.abs(allv[:, 1] - allv[:, 0]))), 3),
                  "mae_bank": round(float(np.median(np.abs(allv[:, 2] - allv[:, 0]))), 3), "levels": levels}
    return res


def leave_one_symbol_out(recs: List[dict], q: str = "size", min_n: int = 40, top: int = 25) -> Dict:
    """For frequent symbols: hide the symbol, predict its median from class backoff, compare with its true median."""
    full = LayoutBank.build(recs)
    table = full.data.get(q, {})
    syms = sorted(((k[2:], e["n"]) for k, e in table.items() if k.startswith("s:") and e["n"] >= min_n),
                  key=lambda t: -t[1])[:top]
    errs, rows = [], []
    for sym, n in syms:
        held = LayoutBank({q: {k: e for k, e in table.items() if k != "s:" + sym}})
        pred, _ = held.estimate(q, chain((sym,)))
        true = table["s:" + sym]["med"]
        errs.append(abs(pred - true))
        rows.append((sym, n, round(true, 3), round(pred, 3)))
    return {"symbols": len(rows), "median_abs_err": round(float(np.median(errs)), 3) if errs else None,
            "worst": sorted(rows, key=lambda t: -abs(t[2] - t[3]))[:6]}


def discrepancies(bank: LayoutBank, top: int = 12) -> Dict[str, List]:
    """Where the engine is most unlike the user: class-level contexts ranked by n * |real - engine| (medians)."""
    out = {}
    for q, table in bank.data.items():
        rows = [(k, e["n"], e["med"], e["eng_med"]) for k, e in table.items()
                if k.startswith(("c:", "sup|c:", "sub|c:")) and e["n"] >= 30]
        rows.sort(key=lambda t: -t[1] * abs(t[2] - t[3]))
        out[q] = [{"ctx": k.replace("\x1f", "→"), "n": n, "user": m, "engine": em} for k, n, m, em in rows[:top]]
    return out


def build_all(fits: Path = FITS) -> Dict:
    recs = [r for r in map(json.loads, open(fits, encoding="utf-8")) if "units" in r]
    bank = LayoutBank.build(recs)
    path = bank.save()
    n_ctx = {q: sum(1 for k in t if k.startswith(("s:", "sup|s:", "sub|s:"))) for q, t in bank.data.items()}
    n_smp = {q: t.get("*", t.get("sup|*", {})).get("n", 0) for q, t in bank.data.items()}
    return {"bank": str(path), "samples": n_smp, "exact_contexts": n_ctx, "heldout": validate(recs),
            "loso_size_corr": leave_one_symbol_out(recs, "size_corr"),
            "engine_vs_user": discrepancies(bank)}
