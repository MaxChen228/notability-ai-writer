#!/usr/bin/env python3
"""
run_paper_3_pdf.py — Benchmark #2: Transcribe 3 Full STEM Papers (Interleaved English Prose +
Inline Math + Complex Display Equations) into a True Variable-Width Apple Pencil Ribbon PDF.

Outputs:
  - outputs/Paper_3_Prose_Benchmark.pdf
"""

import os
import random
import sys
import time
from pathlib import Path

import fitz

from notability_ai.paths import OUTPUTS, ROOT

sys.path.insert(0, str(ROOT))  # the benchmarks package lives at the repo root

from benchmarks.common import CARD_SEED, draw_strokes_vector_pdf, new_bank, save_pdf  # noqa: E402
from benchmarks.paper_3_suite import PAPERS  # noqa: E402
from notability_ai.handwriting.prose_engine import paginate_paper_blocks  # noqa: E402


def main():
    t0 = time.time()
    out_pdf = OUTPUTS / "Paper_3_Prose_Benchmark.pdf"
    bank = new_bank()
    rng = random.Random(CARD_SEED)

    PAGE_W, PAGE_H = 612.0, 792.0  # Portrait US Letter (authentic iPad / Notability notebook feel!)
    doc = fitz.open()
    total_strokes = 0
    paper_page_starts = []

    for paper in PAPERS:
        short_title = str(paper["short_title"])
        blocks = paper["blocks"]
        pages_strokes = paginate_paper_blocks(
            blocks=blocks,
            bank=bank,
            rng=rng,
            page_w=PAGE_W,
            page_h=PAGE_H,
            margin_x=40.0,
            margin_top=52.0,
            margin_bot=38.0,
            base_fs=11.0,
        )
        paper_page_starts.append((short_title, len(doc), len(pages_strokes)))

        for local_p, sts in enumerate(pages_strokes):
            page = doc.new_page(width=PAGE_W, height=PAGE_H)
            # Subtle notebook paper header & faint margin rule
            page.insert_text(
                (40, 26),
                f"Benchmark #2 (Full-Paper Transcription) — {short_title}",
                fontsize=8.5,
                fontname="helv",
                color=(0.24, 0.34, 0.54),
            )
            page.insert_text(
                (PAGE_W - 86, 26),
                f"Page {local_p + 1}/{len(pages_strokes)}",
                fontsize=8.2,
                fontname="helv",
                color=(0.45, 0.50, 0.60),
            )
            page.draw_line((40, 32), (PAGE_W - 40, 32), color=(0.82, 0.86, 0.92), width=0.7)
            draw_strokes_vector_pdf(page, sts, ink_color=(0.05, 0.07, 0.14))
            total_strokes += len(sts)

    save_pdf(doc, out_pdf)
    n_pages = len(doc)
    # Optional: set NBW_PREVIEW_DIR to save 1 representative page per paper as PNG.
    preview_dir = os.environ.get("NBW_PREVIEW_DIR")
    for idx, (stitle, p_start, p_cnt) in enumerate(paper_page_starts):
        if preview_dir:
            doc[p_start].get_pixmap(dpi=150).save(str(Path(preview_dir) / f"paper3_p{idx + 1}.png"))
        print(f"  {stitle}: {p_cnt} pages (starts at PDF p.{p_start + 1})")
    doc.close()

    print(f"DONE in {time.time() - t0:.2f}s -> {out_pdf} ({n_pages} pages, {total_strokes:,} strokes)")


if __name__ == "__main__":
    main()
