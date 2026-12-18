#!/usr/bin/env python3
"""
make_template_ntb.py — Generate a Penmark-style 10x Personal Handwriting Template for Notability.

Creates:
  1. `outputs/Personal_Handwriting_Template_10x.pdf`  (8 pages, US Letter 612x792 pt)
  2. `outputs/Personal_Handwriting_Template_10x.ntb`  (Mac & iPad Notability native import!)
  3. `data/penmark_card/template_spec.json`           (exact box coordinates + 4-line guide Y anchors)

Covers 106 core symbols (a-z, A-Z, 0-9, math operators, Greek) + 14 high-frequency math ligatures
(dx, dt, dy, du, dv, sin, cos, tan, ln, lim, exp, log, sec, det) = 120 rows x 10 spacious boxes!
"""

import argparse
import json
from pathlib import Path

import fitz  # PyMuPDF

from notability_ai.handwriting.ntb_codec import write_ntb
from notability_ai.paths import OUTPUTS, PENMARK

SYMBOLS_ORDERED = (
    list("abcdefghijklmnopqrstuvwxyz")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("0123456789")
    + list("=+-()[]{}|/<>,.:'!*")
    + ["∫", "∞", "∑", "√", "⇒", "→", "≤", "≥", "≠", "±", "·"]
    + ["π", "θ", "α", "β", "γ", "λ", "μ", "ω", "Δ", "∂", "∇", "σ", "φ", "ε"]
    + ["dx", "dt", "dy", "du", "dv", "sin", "cos", "tan", "ln", "lim", "exp", "log", "sec", "det"]
)

# Readable ASCII fallback hints for Unicode math/Greek labels on PDF margin
SYMBOL_SUBLABELS = {
    "∫": "int",
    "∞": "inf",
    "∑": "sum",
    "√": "sqrt",
    "⇒": "=>",
    "→": "->",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "±": "+/-",
    "·": "cdot",
    "π": "pi",
    "θ": "theta",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "λ": "lam",
    "μ": "mu",
    "ω": "omega",
    "Δ": "Delta",
    "∂": "del",
    "∇": "nabla",
    "σ": "sigma",
    "φ": "phi",
    "ε": "eps",
    "'": "prime",
    ",": "comma",
    ".": "dot",
    ":": "colon",
}

PAGE_W, PAGE_H = 612.0, 792.0  # Standard US Letter (pt)
ROWS_PER_PAGE = 15
COLS = 10

MARGIN_L = 114.0  # [20..58] label | [60..110] Guide/Example box | [114..590] 10 writing boxes
MARGIN_R = 22.0
MARGIN_T = 56.0
MARGIN_B = 26.0

EX_X0, EX_X1 = 60.0, 108.0

GRID_W = PAGE_W - MARGIN_L - MARGIN_R  # 476 pt -> 47.6 pt per box
GRID_H = PAGE_H - MARGIN_T - MARGIN_B  # 710 pt -> 47.33 pt per row
CELL_W = GRID_W / COLS
ROW_H = GRID_H / ROWS_PER_PAGE
BOX_PAD_Y = 3.0
BOX_H = ROW_H - 2 * BOX_PAD_Y  # ~41.3 pt usable box height

# Relative Y positions inside each box (0 = top, 1 = bottom)
REL_CAP = 0.22  # Cap-height / ascender line
REL_X = 0.44  # x-height line
REL_BASE = 0.76  # Baseline (write directly on this line!)
REL_DESC = 0.94  # Descender line


def _draw_four_lines(page: fitz.Page, x0: float, x1: float, y_cap: float, y_xh: float, y_base: float, y_desc: float):
    page.draw_line((x0 + 1.5, y_cap), (x1 - 1.5, y_cap), color=(0.88, 0.91, 0.96), width=0.4)
    page.draw_line((x0 + 1.5, y_xh), (x1 - 1.5, y_xh), color=(0.86, 0.88, 0.92), width=0.4, dashes="[2 2] 0")
    page.draw_line((x0 + 1.5, y_base), (x1 - 1.5, y_base), color=(0.62, 0.76, 0.95), width=0.65)
    page.draw_line((x0 + 1.5, y_desc), (x1 - 1.5, y_desc), color=(0.90, 0.90, 0.93), width=0.35)


def build_template(out_pdf: Path, out_ntb: Path, out_spec: Path, copies: int = 10):
    doc = fitz.open()
    n_pages = (len(SYMBOLS_ORDERED) + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE

    spec_cells = []
    unicode_font = None
    for fp in (
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(fp).exists():
            unicode_font = fp
            break

    # Font size calibrated so cap-height ≈ BOX_H * (REL_BASE - REL_CAP) ≈ 22.3 pt -> fontsize ~ 30pt for Arial Unicode
    # (Arial Unicode cap height is ~0.72 * fontsize, x-height is ~0.52 * fontsize)
    GUIDE_FS_SINGLE = 28.5
    GUIDE_FS_2CHAR = 21.0
    GUIDE_FS_3CHAR = 15.5

    for pno in range(n_pages):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        if unicode_font:
            page.insert_font(fontname="UFont", fontfile=unicode_font)
        font_name = "UFont" if unicode_font else "helv"

        # Header
        page.insert_text(
            (20, 28),
            f"Personal Handwriting Template ({copies}x)  —  Page {pno + 1}/{n_pages}",
            fontsize=12.5,
            fontname=font_name,
            color=(0.12, 0.16, 0.28),
        )
        page.insert_text(
            (20, 43),
            "Match the gray Example column's position relative to the 4 lines (solid blue = baseline). Stay inside each box.",
            fontsize=8.2,
            fontname="helv",
            color=(0.40, 0.44, 0.52),
        )

        # Column headers: Ex + 1..10
        page.insert_text((EX_X0 + 11, MARGIN_T - 4), "Example", fontsize=7.2, fontname="helv", color=(0.35, 0.45, 0.68))
        for c in range(copies):
            cx = MARGIN_L + (c + 0.5) * CELL_W
            page.insert_text((cx - 3.5, MARGIN_T - 4), str(c + 1), fontsize=7.5, fontname="helv", color=(0.55, 0.58, 0.65))

        start_idx = pno * ROWS_PER_PAGE
        end_idx = min(len(SYMBOLS_ORDERED), start_idx + ROWS_PER_PAGE)

        for r_local, sym_idx in enumerate(range(start_idx, end_idx)):
            sym = SYMBOLS_ORDERED[sym_idx]
            ry0 = MARGIN_T + r_local * ROW_H + BOX_PAD_Y
            ry1 = ry0 + BOX_H

            # 1) Left label cell
            lbl_rect = fitz.Rect(20, ry0, 56, ry1)
            page.draw_rect(lbl_rect, color=(0.82, 0.85, 0.90), fill=(0.95, 0.97, 1.0), width=0.6)
            sub = SYMBOL_SUBLABELS.get(sym, "")
            fs_sym = 13.0 if len(sym) == 1 else (10.0 if len(sym) == 2 else 8.5)
            y_sym = ry0 + BOX_H * (0.54 if sub else 0.64)
            x_sym = 31 if len(sym) == 1 else (27 if len(sym) == 2 else 24)
            page.insert_text((x_sym, y_sym), sym, fontsize=fs_sym, fontname=font_name, color=(0.08, 0.18, 0.52))
            if sub:
                page.insert_text((24, ry1 - 4.0), sub, fontsize=6.2, fontname="helv", color=(0.45, 0.50, 0.60))

            y_cap = ry0 + BOX_H * REL_CAP
            y_xh = ry0 + BOX_H * REL_X
            y_base = ry0 + BOX_H * REL_BASE
            y_desc = ry0 + BOX_H * REL_DESC

            # 2) Dedicated Example / Alignment Guide column!
            ex_rect = fitz.Rect(EX_X0, ry0, EX_X1, ry1)
            page.draw_rect(ex_rect, color=(0.72, 0.78, 0.88), fill=(0.985, 0.99, 1.0), width=0.65)
            _draw_four_lines(page, EX_X0, EX_X1, y_cap, y_xh, y_base, y_desc)

            gfs = GUIDE_FS_SINGLE if len(sym) == 1 else (GUIDE_FS_2CHAR if len(sym) == 2 else GUIDE_FS_3CHAR)
            if sym in ("∫", "∑", "√"):
                gfs = 24.0
                y_ex = y_base + 1.5
            elif sym in ("=", "+", "-", "<", ">", "≤", "≥", "≠", "±", "→", "⇒", "·", "*"):
                gfs = 22.0
                y_ex = y_base - 1.5
            else:
                y_ex = y_base
            # Center horizontally inside Example box
            est_w = len(sym) * gfs * (0.52 if len(sym) > 1 else 0.56)
            x_ex = max(EX_X0 + 3.0, 0.5 * (EX_X0 + EX_X1) - 0.5 * est_w)
            page.insert_text((x_ex, y_ex), sym, fontsize=gfs, fontname=font_name, color=(0.68, 0.72, 0.78))

            # 3) Draw the 10 writing boxes + identical 4-line typographic guides
            for c in range(copies):
                bx0 = MARGIN_L + c * CELL_W
                bx1 = bx0 + CELL_W
                rect = fitz.Rect(bx0, ry0, bx1, ry1)
                page.draw_rect(rect, color=(0.80, 0.82, 0.86), width=0.55)
                _draw_four_lines(page, bx0, bx1, y_cap, y_xh, y_base, y_desc)

                spec_cells.append(
                    {
                        "page": pno,
                        "row": r_local,
                        "col": c,
                        "symbol": sym,
                        "bbox": [round(bx0, 2), round(ry0, 2), round(bx1, 2), round(ry1, 2)],
                        "y_cap": round(y_cap, 2),
                        "y_xheight": round(y_xh, 2),
                        "y_baseline": round(y_base, 2),
                        "y_descender": round(y_desc, 2),
                    }
                )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_spec.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.subset_fonts()
    except RuntimeError as e:
        print(f"subset_fonts skipped: {e}")
    doc.save(str(out_pdf), deflate=True, garbage=4)
    doc.close()

    spec = {
        "version": 1,
        "copies_per_symbol": copies,
        "num_symbols": len(SYMBOLS_ORDERED),
        "num_pages": n_pages,
        "page_size": [PAGE_W, PAGE_H],
        "x_height_pt": round(BOX_H * (REL_BASE - REL_X), 3),
        "cap_height_pt": round(BOX_H * (REL_BASE - REL_CAP), 3),
        "symbols": SYMBOLS_ORDERED,
        "cells": spec_cells,
    }
    out_spec.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # Package as native Mac/iPad-verified Notability .ntb (0 initial strokes)
    write_ntb(str(out_ntb), str(out_pdf), out_ntb.stem, [])
    print(f"Generated {len(SYMBOLS_ORDERED)} symbols x {copies} copies = {len(spec_cells)} boxes across {n_pages} pages!")
    print(f"  PDF  -> {out_pdf}")
    print(f"  NTB  -> {out_ntb}")
    print(f"  Spec -> {out_spec}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=10)
    ap.add_argument("--out-pdf", default=str(OUTPUTS / "Personal_Handwriting_Template_10x.pdf"))
    ap.add_argument("--out-ntb", default=str(OUTPUTS / "Personal_Handwriting_Template_10x.ntb"))
    ap.add_argument("--out-spec", default=str(PENMARK / "template_spec.json"))
    args = ap.parse_args()
    build_template(Path(args.out_pdf), Path(args.out_ntb), Path(args.out_spec), copies=args.copies)


if __name__ == "__main__":
    main()
