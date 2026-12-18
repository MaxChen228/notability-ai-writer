"""Adaptation: how well the system knows this user's handwriting, and targeted practice to improve it.

audit()                -> per-symbol weaknesses of the glyph card, from evidence in the user's own notes:
                            missing   symbols the user's notes need but the card cannot write (lines skipped)
                            few       symbols with fewer variants than a full template row
                            mismatch  card glyphs that fit the user's real writing worst (median fit residual
                                      of accepted units, layout_fit), i.e. the card variant is not how they
                                      actually write it now
make_practice_sheet()  -> a small template note (same 4-line cells as the master template) for chosen symbols;
                          the filled note is ingested with `nbw card-sync --note <title> --spec <spec> --merge auto`
profile()              -> one summary of what is learned (card, layout bank, held-out numbers), for reports
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import fitz
import numpy as np

from notability_ai.handwriting import layout_fit as F
from notability_ai.handwriting import naturalness as N
from notability_ai.handwriting.symbols import tex_char
from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox
from notability_ai.paths import CARD, DATA, LAYOUT_BANK, LAYOUT_FIT, SCRIPTS

FITS = LAYOUT_FIT / "fits.jsonl"
BANK = LAYOUT_BANK
PRACTICE = DATA / "practice"
FULL_ROW = 10
MIN_OK_UNITS = 15
MAX_PRACTICE = 30  # two template pages


def writable(sym: str) -> str:
    """Engine lookup names -> the character the user writes on a template (same rule the card lookup uses)."""
    return tex_char(sym)


def _card_symbols() -> dict[str, list]:
    return json.loads(CARD.read_text(encoding="utf-8"))["symbols"]


def _fit_records() -> Iterable[dict]:
    if FITS.exists():
        with open(FITS, encoding="utf-8") as f:
            yield from map(json.loads, f)


def _missing_symbols(recs: list[dict]) -> Counter:
    """Lines per missing symbol. New fits record them; older fits are re-rendered (only the skipped lines)."""
    need = Counter()
    redo = []
    for r in recs:
        if r.get("skip") == "missing_glyph":
            if "missing" in r:
                need.update(set(r["missing"]))
            else:
                redo.append(r)
    if redo:
        F._init_worker()
        bank = F._W["bank"]
        for r in redo:
            F._reset_bank(bank, r["id"])
            before = dict(bank.missing)
            with contextlib.suppress(Exception):
                layout_latex_line_texbox(N.engine_latex(r["label"], r["kind"]), 0.0, 0.0, bank, random.Random(r["id"]), fontsize=13.0, max_width=1e9)
            need.update({k for k, v in bank.missing.items() if v > before.get(k, 0)})
    return Counter({writable(k): n for k, n in need.items()})


def audit(top: int = 15) -> dict[str, Any]:
    card = _card_symbols()
    recs = list(_fit_records())
    res_r: dict[str, list[float]] = defaultdict(list)
    seen = Counter()
    for r in recs:
        for u in r.get("units", []):
            if u["sym"] == "_struct":
                continue
            seen[u["sym"]] += 1
            if u.get("unit_ok"):
                res_r[u["sym"]].append(u["r"])
    mismatch = sorted(
        ({"sym": s, "uses": seen[s], "ok": len(v), "median_residual": round(float(np.median(v)), 4)} for s, v in res_r.items() if len(v) >= MIN_OK_UNITS),
        key=lambda d: -d["median_residual"],
    )
    missing = _missing_symbols(recs)
    few = sorted(((s, len(v)) for s, v in card.items() if len(v) < FULL_ROW), key=lambda t: t[1])
    suggest = [s for s, _ in missing.most_common(top)]
    suggest += [s for s, _ in few if s not in suggest]
    suggest += [d["sym"] for d in mismatch[:top] if d["sym"] not in suggest]
    return {
        "card_symbols": len(card),
        "lines_measured": sum("units" in r for r in recs),
        "missing": [{"sym": s, "lines": n} for s, n in missing.most_common(top)],
        "few_variants": [{"sym": s, "variants": n} for s, n in few[:top]],
        "mismatch": mismatch[:top],
        "residual_note": "median fit residual of accepted units, in line heights (lower = card matches real writing)",
        "suggested_practice": suggest[:MAX_PRACTICE],
    }


def make_practice_sheet(symbols: list[str], name: str, copies: int = FULL_ROW) -> dict[str, Any]:
    """Template note for `symbols` (each `copies` cells) in data/practice/<name>/ + a page-1 preview."""
    symbols = list(dict.fromkeys(s.strip() for s in symbols if s.strip()))
    if not symbols or len(symbols) > MAX_PRACTICE:
        raise ValueError(f"1..{MAX_PRACTICE} symbols per sheet (got {len(symbols)})")
    if any(len(s) > 3 for s in symbols):
        raise ValueError("symbols are single characters or ligatures of <= 3 characters")
    if not name or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("name: letters, digits, - and _ only")
    d = PRACTICE / name
    d.mkdir(parents=True, exist_ok=True)
    # The master template's cell geometry and spec format (the ingester reads it); loaded by path, no sys.path edits.
    spec_mod = importlib.util.spec_from_file_location("make_template_ntb", SCRIPTS / "templates" / "make_template_ntb.py")
    mt = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mt)

    saved = mt.SYMBOLS_ORDERED
    ntb, pdf, spec = d / f"Practice-{name}.ntb", d / f"Practice-{name}.pdf", d / "spec.json"
    try:
        mt.SYMBOLS_ORDERED = symbols
        with contextlib.redirect_stdout(io.StringIO()):  # its progress prints would corrupt the CLI's JSON line
            mt.build_template(pdf, ntb, spec, copies=copies)
    finally:
        mt.SYMBOLS_ORDERED = saved
    doc = fitz.open(str(pdf))
    png = d / "page1.png"
    doc[0].get_pixmap(dpi=80).save(str(png))
    return {
        "ntb": str(ntb),
        "spec": str(spec),
        "title": ntb.stem,
        "pages": len(doc),
        "symbols": symbols,
        "preview": str(png),
        "next": f"publish {ntb.name}, fill it on the iPad, then card-sync --note '{ntb.stem}' --spec {spec} --merge auto",
    }


def profile() -> dict[str, Any]:
    def mtime(p: Path) -> str | None:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)) if p.exists() else None

    card = _card_symbols() if CARD.exists() else {}
    out: dict[str, Any] = {
        "glyph_card": {"symbols": len(card), "variants": sum(map(len, card.values())), "updated": mtime(CARD)},
        "layout_bank": {"updated": mtime(BANK)},
    }
    if BANK.exists():
        meta = json.loads(BANK.read_text(encoding="utf-8")).get("_meta", {})
        out["layout_bank"].update({k: v for k, v in meta.items() if not isinstance(v, (list, dict))})
    return out
