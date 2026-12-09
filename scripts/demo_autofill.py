#!/usr/bin/env python3
"""
demo_autofill.py — End-to-End Route 1 Lossless Personal Handwriting Autofill Demo.

Loads the auto-labeled personal Bezier glyph bank (`data/route1_bank/personal_bank_labeled.jsonl`),
detects writable blank zones on a worksheet PDF via PyMuPDF, lays out 2D LaTeX math solutions
using size-matched lossless cubic Bezier strokes (ZERO hardcoded glyph indices!), and writes
a native Mac/iPad-verified Notability `.ntb` file + high-res verification PNG.
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import write_ntb
from notability_ai.pdf_layout import detect_pdf_writable_regions, layout_latex_line_with_backend
from notability_ai.renderer import render_ntb_page_hq
from notability_ai.route1_bank import LosslessPersonalBank


DEFAULT_SOLUTIONS = [
    # Exercise 1: Laplace transform of derivatives (a), (b)
    [
        r"(a)\ L\{y'(t)\} = \int_0^\infty e^{-st} y'(t)\,dt = [e^{-st}y(t)]_0^\infty + s\int_0^\infty e^{-st}y(t)\,dt",
        r"\Rightarrow L\{y'(t)\} = sL\{y(t)\} - y(0), \quad s > \alpha",
        r"(b)\ L\{y''(t)\} = sL\{y'(t)\} - y'(0) = s^2 L\{y(t)\} - sy(0) - y'(0)",
    ],
    # Exercise 2: Solve IVP (a) dy/dt = y - e^{-2t}, y(0) = 1
    [
        r"(a)\ sY(s) - y(0) = Y(s) - \frac{1}{s+2}, \quad y(0) = 1",
        r"(s - 1)Y(s) = 1 - \frac{1}{s+2} = \frac{s+1}{s+2}",
        r"Y(s) = \frac{s+1}{(s-1)(s+2)}",
    ],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=str, required=True, help="Path to blank worksheet PDF")
    ap.add_argument("--bank", type=str, default=str(ROOT / "data" / "penmark_card" / "personal_card.json"))
    ap.add_argument("--out", type=str, default=str(ROOT / "outputs" / "Penmark_Card_Demo.ntb"))
    ap.add_argument("--preview", type=str, default=str(ROOT / "outputs" / "Penmark_Card_Demo_p1.png"))
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    bank = LosslessPersonalBank(args.bank, seed=args.seed)
    print(f"Loaded Route 1 personal bank: {sum(len(v) for v in bank.bank.values())} glyphs across {len(bank.bank)} symbols")

    pages = detect_pdf_writable_regions(args.pdf)
    rng = random.Random(args.seed)
    all_strokes = []

    p0 = pages[0]
    zones = p0["zones"]
    print(f"Detected {len(zones)} writable blank zones on page 1")

    for z_idx, lines in enumerate(DEFAULT_SOLUTIONS):
        if z_idx >= len(zones):
            break
        z = zones[z_idx]
        placer = bank.make_glyph_placer(page_idx=0)
        cur_y = z["y0"] + 26.0
        for li, latex in enumerate(lines):
            sts, bb, bh = layout_latex_line_with_backend(
                latex=latex,
                start_x=z["x0"] + 6.0,
                baseline_y=cur_y,
                glyph_placer=placer,
                rng=rng,
                fontsize=14.5,
                max_width=(z["x1"] - z["x0"]) - 12.0,
                box_final=(li == len(lines) - 1),
                page_idx=0,
            )
            all_strokes.extend(sts)
            cur_y = max(cur_y + 34.0, bb[3] + 24.0)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    info = write_ntb(args.out, args.pdf, Path(args.out).stem, all_strokes)
    render_ntb_page_hq(args.out, args.pdf, 0, out_png=args.preview)
    print("ntb info:", {k: info[k] for k in ("num_strokes",) if k in info})
    print(f"Wrote {len(all_strokes)} lossless Bezier strokes -> {args.out}")
    print(f"Preview rendered -> {args.preview}")


if __name__ == "__main__":
    main()
