#!/usr/bin/env python3
"""
make_master_template_ntb.py — Unified 210-Symbol (10x = 2,100 Boxes) Master Handwriting Template.

Consolidates EVERYTHING into ONE editable Notability `.ntb` notebook (14 pages):
  - Pages 1-10  (150 symbols): PRE-FILLED with the user's existing 1,500 lossless Apple Pencil
    strokes from `data/penmark_card/personal_card.json` (editable; no need to rewrite!).
  - Pages 11-12 (30 symbols):  BLANK — all remaining missing STEM / Greek / Logic / Set symbols
    identified by Boss-100 (`δ Π Θ ℘ ; ⋮ ⊗ ⊕ ≪ ≫ ≻ ≺ ⪰ ⪯ ∖ ⇔ □ ∴ ∵ ≅ ≃ ⊆ ∅ ∘ ⋆ † ∧ ⌣ ∏ ‖`).
  - Pages 13-14 (30 symbols):  BLANK — 30 highest-frequency English prose ligatures & straight 'L'
    (`th he in er an re on at en nd ti es or te of ed is it al ar st to nt ng ing the and ion for mod`).
"""

import argparse
import json
from typing import Any

import make_template_ntb as mt
from make_stem_extension_ntb import EXT_SUBLABELS, EXT_SYMBOLS

from notability_ai.handwriting.ntb_codec import write_ntb
from notability_ai.paths import OUTPUTS, PENMARK

MISSING_STEM_30 = [
    "δ",
    "Π",
    "Θ",
    "℘",
    ";",
    "⋮",
    "⊗",
    "⊕",
    "≪",
    "≫",
    "≻",
    "≺",
    "⪰",
    "⪯",
    "∖",
    "⇔",
    "□",
    "∴",
    "∵",
    "≅",
    "≃",
    "⊆",
    "∅",
    "∘",
    "⋆",
    "†",
    "∧",
    "⌣",
    "∏",
    "‖",
]

ENGLISH_LIG_30 = [
    "th",
    "he",
    "in",
    "er",
    "an",
    "re",
    "on",
    "at",
    "en",
    "nd",
    "ti",
    "es",
    "or",
    "te",
    "of",
    "ed",
    "is",
    "it",
    "al",
    "ar",
    "st",
    "to",
    "nt",
    "ng",
    "ing",
    "the",
    "and",
    "ion",
    "for",
    "mod",
]

EXTRA_SUBLABELS = {
    **EXT_SUBLABELS,
    "δ": "delta",
    "Π": "Pi",
    "Θ": "Theta",
    "℘": "wp",
    ";": "semi",
    "⋮": "vdots",
    "⊗": "otimes",
    "⊕": "oplus",
    "≪": "ll",
    "≫": "gg",
    "≻": "succ",
    "≺": "prec",
    "⪰": "succeq",
    "⪯": "preceq",
    "∖": "setmn",
    "⇔": "iff",
    "□": "Box",
    "∴": "theref",
    "∵": "becaus",
    "≅": "cong",
    "≃": "simeq",
    "⊆": "subeq",
    "∅": "empty",
    "∘": "circ",
    "⋆": "star",
    "†": "dag",
    "∧": "wedge",
    "⌣": "smile",
    "∏": "prod",
    "‖": "norm",
}


def _place_existing_variant_in_cell(variant: dict[str, Any], cell: dict[str, Any]) -> list[dict[str, Any]]:
    """Place a lossless raw_bezier variant into its template cell preserving exact y_baseline alignment."""
    bx0, by0, bx1, by1 = cell["bbox"]
    cell_mx = 0.5 * (bx0 + bx1)
    cell_yb = float(cell["y_baseline"])
    vx0, vy0, vx1, vy1 = variant["bb"]
    vmx = 0.5 * (vx0 + vx1)
    vyb = float(variant.get("y_baseline", vy1))

    # Gentle scale down ONLY if raw glyph exceeds cell box width/height
    vw = max(1.0, vx1 - vx0)
    vh = max(1.0, vy1 - vy0)
    max_w = (bx1 - bx0) - 5.0
    max_h = (by1 - by0) - 4.0
    sc = min(1.0, max_w / vw, max_h / vh)

    dx = cell_mx - vmx * sc
    dy = cell_yb - vyb * sc
    # Clamp vertically so stroke stays cleanly inside cell box
    ny0 = vy0 * sc + dy
    ny1 = vy1 * sc + dy
    if ny0 < by0 + 1.5:
        dy += (by0 + 1.5) - ny0
    elif ny1 > by1 - 1.5:
        dy -= ny1 - (by1 - 1.5)

    out = []
    for st in variant["strokes"]:
        ox, oy = float(st["ox"]) * sc + dx, float(st["oy"]) * sc + dy
        cmds = []
        for seg in st["segs"]:
            op = seg[0]
            if op == "M":
                cmds.append(("M", seg[1] * sc, seg[2] * sc, float(seg[3])))
            elif op == "C":
                cmds.append(("C", seg[1] * sc, seg[2] * sc, seg[3] * sc, seg[4] * sc, seg[5] * sc, seg[6] * sc, float(seg[7])))
            elif op == "L":
                cmds.append(("L", seg[1] * sc, seg[2] * sc, float(seg[3])))
        out.append(
            {
                "page": int(cell["page"]),
                "raw_bezier": (ox, oy, cmds),
                "width": 0.58,
                "dur_ms": int(st.get("dur_ms", 160)),
            }
        )
    return out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()  # --help must not regenerate the templates/specs
    core_120 = list(mt.SYMBOLS_ORDERED)
    master_symbols = core_120 + EXT_SYMBOLS + MISSING_STEM_30 + ENGLISH_LIG_30
    assert len(master_symbols) == 210, f"Expected 210 symbols, got {len(master_symbols)}"
    assert len(set(master_symbols)) == 210, "Duplicate symbols in master list!"

    mt.SYMBOLS_ORDERED = master_symbols
    mt.SYMBOL_SUBLABELS.update(EXTRA_SUBLABELS)

    out_pdf = OUTPUTS / "Personal_Handwriting_Master_10x.pdf"
    out_ntb = OUTPUTS / "Personal_Handwriting_Master_10x.ntb"
    out_spec = PENMARK / "master_spec.json"

    # Build the 14-page blank PDF + master_spec.json
    mt.build_template(out_pdf, out_ntb, out_spec, copies=10)

    # Pre-populate Pages 1-10 with the user's existing 1,500 lossless Apple Pencil variants!
    card = json.loads((PENMARK / "personal_card.json").read_text(encoding="utf-8"))
    spec = json.loads(out_spec.read_text(encoding="utf-8"))
    prefilled_strokes: list[dict[str, Any]] = []
    prefilled_cells = 0
    for cell in spec["cells"]:
        sym = cell["symbol"]
        ci = int(cell["col"])
        variants = card["symbols"].get(sym, [])
        if ci < len(variants):
            prefilled_strokes.extend(_place_existing_variant_in_cell(variants[ci], cell))
            prefilled_cells += 1

    info = write_ntb(str(out_ntb), str(out_pdf), "Personal_Handwriting_Master_10x", prefilled_strokes)
    print(
        f"Master Template built: 210 symbols (14 pages), prefilled {prefilled_cells}/1500 existing cells ({info['num_strokes']} strokes), 600 new blank cells (Pages 11-14) -> {out_ntb}"
    )


if __name__ == "__main__":
    main()
