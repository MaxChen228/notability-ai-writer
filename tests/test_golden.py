"""Golden render snapshot: the engine's output must stay byte-identical across refactors.

Hashes the strokes produced for fixed inputs + seeds (Boss-100 formulas, the same with the user layout
bank, the 3-paper prose benchmark, and an .ntb write/read round trip). A behaviour-preserving refactor
keeps every hash; an intended output change (or a card-sync) regenerates them. The same snapshot under
engine_knobs.LEGACY pins that the pre-ship engine stays reachable by knobs (render_hashes_legacy.json):

    NBW_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "golden" / "render_hashes.json"
GOLDEN_LEGACY = Path(__file__).parent / "golden" / "render_hashes_legacy.json"
CARD = ROOT / "data" / "penmark_card" / "personal_card.json"
LAYOUT_BANK = ROOT / "data" / "layout_fit" / "layout_bank.json"
SEED = 20261209

pytestmark = pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")


def _norm(o):
    if isinstance(o, dict):
        return {str(k): _norm(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [_norm(v) for v in o]
    if isinstance(o, np.ndarray):
        return _norm(o.tolist())
    if isinstance(o, (float, np.floating)):
        return round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(_norm(obj), separators=(",", ":"), default=repr).encode()).hexdigest()[:16]


def _boss(layout=None, limit=None):
    from benchmarks.boss_100_suite import BOSS_100
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    bank = LosslessPersonalBank(str(CARD), seed=SEED)
    rng = random.Random(SEED)
    out = {}
    for i, (_, _name, tex) in enumerate(BOSS_100[:limit]):
        sts, bb, _ = layout_latex_line_texbox(tex.strip(), 0.0, 0.0, bank, rng, fontsize=13.0, max_width=1e9, stats={}, layout=layout)
        out[f"{i:03d}"] = _h([sts, bb])
    return out


def _compute() -> dict:
    from benchmarks.paper_3_suite import PAPERS
    from notability_ai.handwriting.flow import _load_layout
    from notability_ai.handwriting.ntb_codec import read_ntb, write_ntb
    from notability_ai.handwriting.prose_engine import paginate_paper_blocks
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank

    res = {"boss100": _boss()}
    if LAYOUT_BANK.exists():
        res["boss30_layout"] = _boss(layout=_load_layout(True, ROOT), limit=30)

    bank = LosslessPersonalBank(str(CARD), seed=SEED)
    rng = random.Random(SEED)
    pages_all = []
    for p in PAPERS:
        pages = paginate_paper_blocks(
            blocks=p["blocks"], bank=bank, rng=rng, page_w=612.0, page_h=792.0, margin_x=40.0, margin_top=52.0, margin_bot=38.0, base_fs=11.0
        )
        pages_all.append(pages)
    res["paper3"] = {f"{i}": _h(pg) for i, pg in enumerate(pages_all)}

    pdf = ROOT / "data" / "demo" / "Homework5.pdf"
    if pdf.exists():
        from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

        sts, _, _ = layout_latex_line_texbox(r"\int_0^\infty e^{-st} f(t)\,dt = F(s)", 80.0, 120.0, bank, random.Random(SEED), fontsize=13.0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "g.ntb")
            write_ntb(p, str(pdf), "Golden", sts, base_ts_ms=1_700_000_000_000)
            rb = read_ntb(p)
            res["ntb"] = _h([sorted(rb["zip_entries"]), rb["assets"], rb["live_strokes"]])
    return res


@pytest.mark.parametrize("golden, knobs", [(GOLDEN, None), (GOLDEN_LEGACY, "LEGACY")], ids=["shipped", "legacy"])
def test_golden_render_hashes(golden, knobs):
    from notability_ai.handwriting import engine_knobs

    with engine_knobs.use(getattr(engine_knobs, knobs) if knobs else {}):
        got = _compute()
    if os.environ.get("NBW_UPDATE_GOLDEN") or not golden.exists():
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        pytest.skip(f"golden written -> {golden}")
    want = json.loads(golden.read_text())
    diffs = []
    for sect in sorted(set(want) | set(got)):
        w, g = want.get(sect), got.get(sect)
        if isinstance(w, dict) and isinstance(g, dict):
            diffs += [f"{sect}[{k}]" for k in sorted(set(w) | set(g)) if w.get(k) != g.get(k)]
        elif w != g:
            diffs.append(sect)
    assert not diffs, f"render output changed in {len(diffs)} item(s): {diffs[:20]}"
