"""Layout bank: the user's real glyph placement statistics, by context, with hierarchical backoff.

Input: data/layout_fit/fits.jsonl (layout_fit: user's ink box `real_box` per glyph unit, `unit_ok` units only, and
each unit's structural level path `lvl` from the engine: ^ sup, _ sub, n/d fraction, r radicand, t text run).
Lengths are in the line's own x-height: median over BASE-level letters/digits of ink height / class height ratio.

Per item the user's value and the engine's value are measured the same way (real_box vs eng_box):
  size        glyph size / x-height (height; width for flat symbols)    ctx: symbol            base level only
  gap         ink-to-ink gap to the previous same-level group (base + its scripts), no struct in between
              ctx: (prev, cur) [+ '|sp' when a text run has an engine word space there]
  script_dx   base right edge -> first script glyph                     ctx: rel | (base, script)
  script_dy   script centre - base baseline (y down: sup < 0)           ctx: rel | (base, script); no descender bases
  script_size script glyph size / its class ratio / line x-height       ctx: rel | (base, script)
  join        P(one pen stroke runs through both neighbours)             ctx: (prev, cur)
  (rel = sup / sub / over / under (stacked limits, brace and arrow labels); gap ctx tags: |S |F |T |sp, see _meta)
Derived residual tables (what generation should use, so the engine's own per-glyph/kerning information is kept):
  size_res = log(user / engine),  gap_res = user - engine   (others: <q>_res = user - engine)

Context keys back off  exact symbols -> subclasses -> atom classes -> '*'; estimates shrink toward the parent by
n/(n+K). Samples (<= MAX_SAMPLES per key) are stored so generation can resample the user's real values.
"""

from __future__ import annotations

import json
import random
import zlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from notability_ai.handwriting.symbols import IDEAL_HEIGHT_RATIO, TALL_OPS, classify_symbol
from notability_ai.paths import LAYOUT_BANK, LAYOUT_FIT, OUTPUTS, ROUTE2_SEQ

FITS = LAYOUT_FIT / "fits.jsonl"
BANK = LAYOUT_BANK
K = 10.0  # shrinkage strength (pseudo-count of the parent level)
MAX_SAMPLES = 256
MIN_XH_UNITS = 3  # letters/digits needed to estimate a line's x-height
FLAT = 0.35  # glyph ink h/w below this: size measured by width (height of a stroke is noise)
SPACE_XH = 0.45  # prose: engine gap above this (in engine x-heights) = a word space

REL = {"=", "⇒", "⇔", "→", "≤", "≥", "≠", "<", ">", "≈", "≡", "∝", "∈", "∉", "⊂", "⊆", "∪", "∩", "≪", "≫", "≻", "≺", "⪰", "⪯", "≅", "≃", "⊥", "∥", "~"}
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
        cls = classify_symbol(sym)
        return {"x_height": "lower", "descender": "lower_desc", "full_descender": "lower_desc"}.get(cls, "lower_asc")
    return "other"


ATOM = {
    "lower": "ord",
    "lower_asc": "ord",
    "lower_desc": "ord",
    "upper": "ord",
    "digit": "ord",
    "greek": "ord",
    "word": "word",
    "bar": "ord",
    "other": "ord",
    "rel": "rel",
    "bin": "bin",
    "bigop": "op",
    "open": "open",
    "close": "close",
    "punct": "punct",
    "prime": "prime",
    "struct": "struct",
    "accent": "accent",
}


def chain(syms: tuple[str, ...], tag: str = "") -> list[str]:
    """Context keys from most to least specific for a tuple of symbols (+ optional tag such as '|sp')."""
    subs = tuple(subclass(s) for s in syms)
    atoms = tuple(ATOM[s] for s in subs)
    return ["s:" + "\x1f".join(syms) + tag, "c:" + "\x1f".join(subs) + tag, "a:" + "\x1f".join(atoms) + tag, "*" + tag]


# ------------------------------------------------------------------ per-line geometry
def _h(b) -> float:
    return b[3] - b[1]


def _w(b) -> float:
    return b[2] - b[0]


def _eff(lvl: str) -> str:
    """Level path without text-run marks: text glyphs sit on the same level as the math around them."""
    return lvl.replace("t", "")


def _is_base(u: dict) -> bool:
    return not any(c in _eff(u["lvl"]) for c in "^_ndou")


def _ratio(sym: str) -> float:
    return IDEAL_HEIGHT_RATIO.get(classify_symbol(sym), 1.0)


def _xh(units: list[dict], box: str) -> float | None:
    est = [_h(u[box]) / _ratio(u["sym"]) for u in units if _is_base(u) and subclass(u["sym"]) in LETTER_SUBS and u[box] is not None]
    return float(np.median(est)) if len(est) >= MIN_XH_UNITS else None


def xe_per_fs(recs: Iterable[dict], fontsize: float = 13.0) -> float:
    """Engine x-height per font size (layout_fit renders at 13 pt): fallback for lines with too few letters."""
    v = [x for x in (_xh(r["units"], "eng_box") for r in recs) if x]
    return round(float(np.median(v)) / fontsize, 4) if v else 0.0


def flat_symbols(recs: Iterable[dict]) -> list[str]:
    """Symbols whose engine ink is flat (median h/w < FLAT): their size is measured by width (fixed per symbol)."""
    asp: dict[str, list[float]] = {}
    for r in recs:
        for u in r["units"]:
            b = u["eng_box"]
            if _w(b) > 0:
                asp.setdefault(u["sym"], []).append(_h(b) / _w(b))
    return sorted(k for k, v in asp.items() if np.median(v) < FLAT)


SCRIPT_ROLES = {"^": "sup", "_": "sub", "o": "over", "u": "under"}


def _relations(units: list[dict]):
    """('hz', prev, cur, group_right_real, group_right_eng) and (sup|sub|over|under, base, script, None, None) from
    the engine's level paths. Same-level neighbours skip over the previous group's scripts/limits and accents (the
    gap is measured from the group's right edge) and are dropped when a struct (fraction, radical, tall delimiter),
    a fraction/radical part, or a non-ok glyph of the group lies in between."""
    for j, u in enumerate(units):
        if subclass(u["sym"]) in NO_RELATION:
            continue
        L = _eff(u["lvl"])
        is_script = L[-1:] in SCRIPT_ROLES
        if is_script and j > 0 and _eff(units[j - 1]["lvl"]) == L:
            is_script = False  # not the first glyph of its script group: an ordinary neighbour inside it
        target = L[:-1] if is_script else L
        right_r, right_e, ok, k = -np.inf, -np.inf, True, j - 1
        while k >= 0:
            v = units[k]
            lv = _eff(v["lvl"])
            accent = subclass(v["sym"]) == "accent"
            if lv == target and not accent:
                break
            if not (lv == target or (lv.startswith(target) and lv[len(target)] in SCRIPT_ROLES)):
                k = -1  # a fraction/radical part or an outer level: no clean predecessor
                break
            if is_script:
                pass  # a sibling script/limit between base and script does not invalidate the relation
            elif not v["unit_ok"]:
                ok = False
            else:
                right_r = max(right_r, v["real_box"][2])
                right_e = max(right_e, v["eng_box"][2])
            k -= 1
        if k < 0 or not ok or subclass(units[k]["sym"]) in NO_RELATION:
            continue
        p = units[k]
        if is_script:
            yield SCRIPT_ROLES[L[-1]], p, u, None, None
        else:
            yield "hz", p, u, max(right_r, p["real_box"][2] if p["real_box"] else -np.inf), max(right_e, p["eng_box"][2])


def _level_tag(lvl: str) -> str:
    """|S inside a script/limit, |F inside a fraction/radical, |T a text run (prose letters space differently)."""
    L = _eff(lvl)
    if any(c in L for c in "^_ou"):
        return "|S"
    if any(c in L for c in "ndr"):
        return "|F"
    return "|T" if "t" in lvl else ""


def samples_from_line(rec: dict, flat: set) -> dict[str, list[tuple[list[str], float, float]]]:
    """quantity -> [(context chain, user value, engine value)] for one fitted line."""
    out: dict[str, list[tuple[list[str], float, float]]] = {}
    units = rec["units"]
    good = [u for u in units if u["unit_ok"]]
    xr, xe = _xh(good, "real_box"), _xh(good, "eng_box")
    if not xr or not xe:
        return out

    def add(q, ctx, rv, ev):
        out.setdefault(q, []).append((ctx, float(rv), float(ev)))

    def size(u, box, xh):
        return (_w(u[box]) if u["sym"] in flat else _h(u[box])) / xh

    for u in good:
        if _is_base(u) and subclass(u["sym"]) not in ("word", "struct", "accent"):
            add("size", chain((u["sym"],)), size(u, "real_box", xr), size(u, "eng_box", xe))
    for rel, p, u, rr, re_ in _relations(units):
        if not (p["unit_ok"] and u["unit_ok"]):
            continue
        pr, ur, pe, ue = p["real_box"], u["real_box"], p["eng_box"], u["eng_box"]
        if rel == "hz":
            eng_gap = (ue[0] - re_) / xe
            space = u.get("spb") or (("t" in p["lvl"] or "t" in u["lvl"]) and eng_gap > SPACE_XH)
            tag = _level_tag(u["lvl"]) + ("|sp" if space else "")
            joined = u["i"] in p.get("split_with", [])  # one pen stroke runs through both: no measurable gap
            add("join", chain((p["sym"], u["sym"]), tag), float(joined), 0.0)
            if not joined:
                add("gap", chain((p["sym"], u["sym"]), tag), (ur[0] - rr) / xr, eng_gap)
            continue
        if rel in ("over", "under"):
            continue  # centred limits need centre/clearance measures, not script edge offsets (not modelled yet)
        ctx = [f"{rel}|{k}" for k in chain((p["sym"], u["sym"]))]
        add("script_dx", ctx, (ur[0] - pr[2]) / xr, (ue[0] - pe[2]) / xe)
        if classify_symbol(p["sym"]) not in ("descender", "full_descender"):
            add("script_dy", ctx, ((ur[1] + ur[3]) / 2 - pr[3]) / xr, ((ue[1] + ue[3]) / 2 - pe[3]) / xe)
        if u["sym"] not in flat and subclass(u["sym"]) in LETTER_SUBS:
            add("script_size", ctx, _h(ur) / _ratio(u["sym"]) / xr, _h(ue) / _ratio(u["sym"]) / xe)
    return out


def _res(q: str, rv: float, ev: float) -> float | None:
    if q == "size":
        return float(np.log(rv / ev)) if rv > 0 and ev > 0 else None
    return rv - ev


QUANTITIES = ("size", "gap", "join", "script_dx", "script_dy", "script_size")


def collect(recs: Iterable[dict], flat: set) -> dict[str, list[tuple[list[str], float, float]]]:
    items: dict[str, list[tuple[list[str], float, float]]] = {}
    for rec in recs:
        for q, it in samples_from_line(rec, flat).items():
            items.setdefault(q, []).extend(it)
    return items


# ------------------------------------------------------------------ bank
class LayoutBank:
    def __init__(self, data: dict[str, dict[str, dict]]):
        self.data = data

    @classmethod
    def from_items(cls, items: dict[str, list[tuple[list[str], float, float]]], flat: list[str], seed: int = 0) -> LayoutBank:
        acc: dict[str, dict[str, list[float]]] = {}
        eng: dict[str, dict[str, list[float]]] = {}
        for q, its in items.items():
            for ctx, rv, ev in its:
                r = None if q == "join" else _res(q, rv, ev)  # join: the engine never joins, residual = rate
                for key in ctx:
                    acc.setdefault(q, {}).setdefault(key, []).append(rv)
                    eng.setdefault(q, {}).setdefault(key, []).append(ev)
                    if r is not None:
                        acc.setdefault(q + "_res", {}).setdefault(key, []).append(r)
                        eng.setdefault(q + "_res", {}).setdefault(key, []).append(0.0)
        rnd = random.Random(seed)
        data: dict[str, dict[str, dict]] = {
            "_meta": {
                "flat": flat,
                "units": "line x-heights (base-level letters/digits); y down",
                "gap": "ink-to-ink from the previous same-level group's right edge (base + its scripts/limits/accents)",
                "join": "P(one pen stroke runs through both glyphs); such pairs have no gap sample",
                "script_dy": "script ink centre minus base INK bottom (not the baseline); descender bases excluded",
                "tags": "|S inside a script/limit, |F inside a fraction/radical, |T text run, |sp word or \\quad space",
            }
        }
        for q, keys in acc.items():
            data[q] = {}
            for key, v in keys.items():
                a = np.asarray(v)
                med = float(np.mean(a)) if q.startswith("join") else float(np.median(a))  # join: a probability
                spread = {} if q.startswith("join") else {"mad": round(float(np.median(np.abs(a - med))), 4)}
                data[q][key] = {
                    "n": len(a),
                    "med": round(med, 4),
                    **spread,
                    "eng_med": round(float(np.mean(eng[q][key]) if q.startswith("join") else np.median(eng[q][key])), 4),
                    "samples": [round(x, 3) for x in (rnd.sample(v, MAX_SAMPLES) if len(v) > MAX_SAMPLES else v)],
                }
        return cls(data)

    @classmethod
    def build(cls, recs: list[dict], seed: int = 0) -> LayoutBank:
        flat = flat_symbols(recs)
        bank = cls.from_items(collect(recs, set(flat)), flat, seed)
        bank.data["_meta"]["xe_per_fs"] = xe_per_fs(recs)
        return bank

    def estimate(self, q: str, ctx: list[str]) -> tuple[float | None, str]:
        """Shrinkage median along the backoff chain; returns (value, most specific level with n >= K)."""
        table = self.data.get(q, {})
        est, used = None, "none"
        for key in reversed(ctx):  # general -> specific
            e = table.get(key)
            if e is None:
                continue
            est = e["med"] if est is None else (e["n"] * e["med"] + K * est) / (e["n"] + K)
            if e["n"] >= K or used == "none":
                used = key.split(":")[0] if ":" in key else key
        return est, used

    def sample(self, q: str, ctx: list[str], rng: random.Random) -> float | None:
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
    def load(cls, path: Path = BANK) -> LayoutBank:
        return cls(json.loads(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ validation + report
_NOTE: dict[str, str] = {}


def _split(rec_id: str) -> bool:
    """Deterministic ~20% held-out, grouped by source note (lines of one note/session are correlated)."""
    if not _NOTE:
        for ln in open(ROUTE2_SEQ / "lines_labeled.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            _NOTE[r["id"]] = r.get("note", r["id"])
    return zlib.crc32(_NOTE.get(rec_id, rec_id).encode()) % 5 == 0


def _predict(bank: LayoutBank, q: str, ctx: list[str], ev: float) -> tuple[float | None, str]:
    """Generation-time prediction: engine value corrected by the residual table."""
    if q == "join":
        return bank.estimate(q, ctx)
    r, used = bank.estimate(q + "_res", ctx)
    if r is None:
        return None, used
    return (ev * float(np.exp(r)) if q == "size" else ev + r), used


def _bias(rows: list[tuple[str, float, float, float]], min_group: int, mean: bool = False) -> tuple[float | None, float | None, float]:
    """n-weighted |group median(user) - group median(prediction)| for engine and bank; coverage of the groups."""
    groups: dict[str, list[tuple[float, float, float]]] = {}
    for key, rv, ev, pv in rows:
        groups.setdefault(key, []).append((rv, ev, pv))
    be = bb = tot = 0.0
    for g in groups.values():
        if len(g) < min_group:
            continue
        a = np.array(g)
        agg = np.mean if mean else np.median  # join is a probability: compare rates, not medians
        m = agg(a[:, 0])
        be += len(g) * abs(m - agg(a[:, 1]))
        bb += len(g) * abs(m - agg(a[:, 2]))
        tot += len(g)
    if not tot:
        return None, None, 0.0
    return round(be / tot, 3), round(bb / tot, 3), round(tot / len(rows), 3)


def validate(recs: list[dict]) -> dict:
    """Held-out lines (20%, by id hash). Per quantity, engine vs bank (engine + residual):
    bias at exact-symbol level (groups >= 5) and class level (groups >= 20), with the share of samples covered;
    mae = per-sample median absolute error (bounded below by the user's own natural variation)."""
    train_recs = [r for r in recs if not _split(r["id"])]
    flat = flat_symbols(train_recs)
    train = LayoutBank.from_items(collect(train_recs, set(flat)), flat)
    test = collect((r for r in recs if _split(r["id"])), set(flat))
    res = {}
    for q in QUANTITIES:
        rows, levels = [], {}
        for ctx, rv, ev in test.get(q, []):
            pv, used = _predict(train, q, ctx, ev)
            if pv is None:
                continue
            rows.append((ctx, rv, ev, pv))
            levels[used] = levels.get(used, 0) + 1
        if not rows:
            continue
        a = np.array([r[1:] for r in rows])
        es, bs, cs = _bias([(c[0], rv, ev, pv) for c, rv, ev, pv in rows], 5, q == "join")
        ec, bc, cc = _bias([(c[1], rv, ev, pv) for c, rv, ev, pv in rows], 20, q == "join")
        res[q] = {
            "n": len(rows),
            "bias_sym": [es, bs, cs],
            "bias_class": [ec, bc, cc],
            "mae": [round(float(np.median(np.abs(a[:, 1] - a[:, 0]))), 3), round(float(np.median(np.abs(a[:, 2] - a[:, 0]))), 3)],
            "levels": levels,
        }
    return res


def leave_one_symbol_out(recs: list[dict], min_n: int = 40, top: int = 25) -> dict:
    """Unseen-symbol test for size_res: rebuild the bank WITHOUT any sample of the symbol, predict its median
    correction from class backoff, compare with its true median; baseline = predict 0 (no correction)."""
    flat = flat_symbols(recs)
    items = collect(recs, set(flat))
    full = LayoutBank.from_items(items, flat)
    table = full.data["size_res"]
    syms = sorted(((k[2:], e["n"]) for k, e in table.items() if k.startswith("s:") and e["n"] >= min_n), key=lambda t: -t[1])[:top]
    rows = []
    for sym, n in syms:
        held = LayoutBank.from_items({"size": [it for it in items["size"] if it[0][0] != "s:" + sym]}, flat)
        pred, _ = held.estimate("size_res", chain((sym,)))
        rows.append((sym, n, table["s:" + sym]["med"], round(pred, 3)))
    err = [abs(t - p) for _, _, t, p in rows]
    zero = [abs(t) for _, _, t, _ in rows]
    return {
        "symbols": len(rows),
        "median_abs_err": round(float(np.median(err)), 3),
        "predict0_err": round(float(np.median(zero)), 3),
        "worst": sorted(rows, key=lambda t: -abs(t[2] - t[3]))[:6],
    }


def discrepancies(bank: LayoutBank, top: int = 12) -> dict[str, list]:
    """Where the engine is most unlike the user: class-level contexts ranked by n * |user - engine| (medians)."""
    out = {}
    for q in QUANTITIES:
        rows = [
            (k, e["n"], e["med"], e["eng_med"])
            for k, e in bank.data.get(q, {}).items()
            if k.startswith(("c:", "sup|c:", "sub|c:", "over|c:", "under|c:")) and e["n"] >= 30
        ]
        rows.sort(key=lambda t: -t[1] * abs(t[2] - t[3]))
        out[q] = [{"ctx": k.replace("\x1f", "→"), "n": n, "user": m, "engine": em} for k, n, m, em in rows[:top]]
    return out


def build_all(fits: Path = FITS) -> dict:
    recs = [r for r in map(json.loads, open(fits, encoding="utf-8")) if "units" in r]
    bank = LayoutBank.build(recs)
    path = bank.save()
    n_smp = {q: next((e["n"] for k, e in t.items() if k.endswith("*")), 0) for q, t in bank.data.items() if q in QUANTITIES}
    chart = plot_report(bank, OUTPUTS / "layout_qa" / "engine_vs_user.png")
    return {
        "bank": str(path),
        "chart": str(chart),
        "samples": n_smp,
        "heldout": validate(recs),
        "loso_size": leave_one_symbol_out(recs),
        "engine_vs_user": discrepancies(bank),
    }


# ------------------------------------------------------------------ visual report
USER_C, ENGINE_C, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
TITLES = {
    "gap": "Ink-to-ink gap between neighbours (x-heights)",
    "join": "Share of neighbour pairs written in one stroke (rate, not median)",
    "size": "Glyph size (x-heights)",
    "script_dx": "Script horizontal offset from base (x-heights)",
    "script_dy": "Script vertical centre vs base baseline (x-heights; up < 0)",
    "script_size": "Script glyph size (line x-heights)",
}


def plot_report(bank: LayoutBank, out: Path, top: int = 12) -> Path:
    """Dumbbell per class-level context: user median (blue circle, bar = user IQR) vs engine median (orange diamond),
    contexts ranked by n * |user - engine|. Values labelled (orange is below 3:1 contrast)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Arial Unicode MS", "DejaVu Sans"]
    qs = [q for q in QUANTITIES if bank.data.get(q)]
    rows = {q: discrepancies(bank, top)[q] for q in qs}
    fig, axes = plt.subplots(
        len(qs), 1, figsize=(11, sum(1.2 + 0.36 * len(rows[q]) for q in qs)), gridspec_kw={"height_ratios": [1.2 + 0.36 * len(rows[q]) for q in qs]}
    )
    for ax, q in zip(np.atleast_1d(axes), qs):
        rs = rows[q][::-1]
        table = bank.data[q]
        for y, r in enumerate(rs):
            key = r["ctx"].replace("→", "\x1f")
            if q != "join":  # a 0/1 rate has no meaningful spread band
                lo, hi = np.percentile(np.asarray(table[key]["samples"]), [25, 75])
                ax.plot([lo, hi], [y, y], color=USER_C, alpha=0.25, lw=6, solid_capstyle="round", zorder=1)
            ax.plot([r["user"], r["engine"]], [y, y], color="#b0b0b0", lw=1.5, zorder=2)
            ax.scatter([r["engine"]], [y], marker="D", s=46, color=ENGINE_C, edgecolor="white", linewidth=1.5, zorder=3)
            ax.scatter([r["user"]], [y], marker="o", s=60, color=USER_C, edgecolor="white", linewidth=1.5, zorder=4)
            left, right = sorted([(r["user"], "u"), (r["engine"], "e")])
            for (v, who), ha, _dx in ((left, "right", -0.03), (right, "left", 0.03)):
                ax.annotate(
                    f"{v:.2f}",
                    (v, y),
                    xytext=(-6 if ha == "right" else 6, 0),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=8,
                    color=INK if who == "u" else INK2,
                )
        lab = [
            f"{r['ctx'].split(':', 1)[1].replace('|sp', ' (space)').replace('|S', ' [in script]').replace('|F', ' [in frac]').replace('|T', ' [text]')}"
            f"   n={r['n']}"
            for r in rs
        ]
        lab = [(r["ctx"].split("|")[0] + " · " if r["ctx"].startswith(("sup|", "sub|", "over|", "under|")) else "") + l for r, l in zip(rs, lab)]
        ax.set_yticks(range(len(rs)), lab, fontsize=9, color=INK)
        ax.set_title(TITLES[q], loc="left", fontsize=11, color=INK, pad=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(axis="x", colors=INK2, labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.12)
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=USER_C, label="you (median; band = middle 50%)", ms=8),
            Line2D([], [], marker="D", ls="", color=ENGINE_C, label="engine (median)", ms=7),
        ],
        loc="upper right",
        frameon=False,
        fontsize=9,
        ncol=2,
    )
    fig.suptitle("Where the engine's layout differs most from your handwriting", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out
