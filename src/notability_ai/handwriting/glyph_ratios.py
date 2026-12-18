"""In-context glyph height ratios (glyph ink height / the line's x-height) fitted from real notes.

The card's own proportions are slow, careful writing; real notes have a smaller x-height relative to ascenders and
deeper descenders. `fit()` measures every well-localized base-level unit in data/layout_fit/fits.jsonl (lines from
the `opt` + `harvest` note splits only, so `audit` stays untouched), divides its real ink height by the median height
of the plain x-height letters on the same line, and stores per-symbol and per-class medians. The engine uses the
table only when the `ratio_table` knob points at it (see route1_bank._letter_scale).

    uv run python -m notability_ai.handwriting.glyph_ratios [out.json]
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

from notability_ai.handwriting.symbols import classify_symbol
from notability_ai.paths import LAYOUT_FIT, ROOT, ROUTE2_SEQ

XH_LETTERS = frozenset("acemnorsuvwxz")
MIN_SYM_N = 25
MIN_CLASS_N = 50


def _h(box: list[float]) -> float:
    return box[3] - box[1]


def fit(fits: Path = LAYOUT_FIT / "fits.jsonl", labeled: Path = ROUTE2_SEQ / "lines_labeled.jsonl") -> dict:
    from notability_ai.handwriting.naturalness import note_split

    note_of = {r["id"]: r.get("note", r["id"]) for r in map(json.loads, open(labeled, encoding="utf-8"))}
    by_sym: dict[str, list[float]] = defaultdict(list)
    lines = 0
    for r in map(json.loads, open(fits, encoding="utf-8")):
        if note_split(note_of.get(r["id"], r["id"])) == "audit":
            continue
        units = [u for u in r.get("units", []) if u.get("unit_ok") and u["lvl"].replace("t", "") == "" and _h(u["real_box"]) > 0]
        xh = [_h(u["real_box"]) for u in units if u["sym"] in XH_LETTERS]
        if len(xh) < 2:
            continue
        lines += 1
        x = st.median(xh)
        for u in units:
            by_sym[u["sym"]].append(_h(u["real_box"]) / x)
    by_cls: dict[str, list[float]] = defaultdict(list)
    for s, v in by_sym.items():
        by_cls[classify_symbol(s)] += v
    return {
        "source": str(fits.relative_to(ROOT)) if fits.is_relative_to(ROOT) else str(fits),
        "splits": ["opt", "harvest"],
        "lines": lines,
        "symbol": {s: round(st.median(v), 3) for s, v in sorted(by_sym.items()) if len(v) >= MIN_SYM_N},
        "symbol_n": {s: len(v) for s, v in sorted(by_sym.items()) if len(v) >= MIN_SYM_N},
        "class": {c: round(st.median(v), 3) for c, v in sorted(by_cls.items()) if len(v) >= MIN_CLASS_N},
    }


@cache
def load(path: str) -> tuple[dict[str, float], dict[str, float]]:
    """(per-symbol, per-class) ratios from a fitted table; a relative path is taken from the repo root."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"glyph ratio table {p} missing; build it with `uv run python -m notability_ai.handwriting.glyph_ratios {p}`")
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["symbol"], d["class"]


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    res = fit()
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if out is None:
        print(txt)
    elif out.exists():
        sys.exit(f"refusing to overwrite {out}")
    else:
        out.write_text(txt + "\n", encoding="utf-8")
        print(f"wrote {out}: {res['lines']} lines, {len(res['symbol'])} symbols, classes {res['class']}")
