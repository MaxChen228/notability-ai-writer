#!/usr/bin/env python3
"""
run_boss_100_pdf.py — 100-Page Full-Bleed Top/Bottom Comparison PDF Benchmark.

Each of the 100 Landscape pages contains ONLY ONE equation:
  - Top half:    Handwriting Engine vector render (with diagnostic status badge)
  - Bottom half: Standard publication-grade LaTeX vector render (compiled via pdflatex)

Outputs:
  - outputs/Boss_100_Benchmark.pdf       (exactly 100 pages, full vector)
  - outputs/Boss_100_Diagnostics.json    (parse errors, fallback symbols, stroke counts)
"""

import json
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fitz

from notability_ai.paths import OUTPUTS, ROOT

sys.path.insert(0, str(ROOT))  # the benchmarks package lives at the repo root

from benchmarks.boss_100_suite import BOSS_100  # noqa: E402
from benchmarks.common import (  # noqa: E402
    CARD_SEED,
    draw_strokes_vector_pdf,
    new_bank,
    save_pdf,
    scale_and_center_strokes,
)
from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox  # noqa: E402


def compile_latex_reference_pdf(items: list[tuple], workdir: Path) -> Path:
    """Compile all 100 equations in ONE pdflatex pass into a 100-page tight-cropped vector PDF."""
    tex_lines = [
        r"\documentclass[border=4pt,multi=eqbox]{standalone}",
        r"\usepackage{amsmath,amssymb,amsfonts,mathtools,bm}",
        r"\newenvironment{eqbox}{$\displaystyle}{$\ignorespaces}",
        r"\begin{document}",
    ]
    for _, _, tex in items:
        clean = tex.strip()
        tex_lines.append(r"\begin{eqbox}")
        tex_lines.append(clean)
        tex_lines.append(r"\end{eqbox}")
    tex_lines.append(r"\end{document}")

    tex_path = workdir / "boss100_ref.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")
    proc = subprocess.run(
        ["/Library/TeX/texbin/pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=str(workdir),
        capture_output=True,
        text=True,
    )
    ref_pdf = workdir / "boss100_ref.pdf"
    if proc.returncode != 0 or not ref_pdf.exists():
        raise RuntimeError(f"pdflatex failed (rc={proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-500:]}")
    return ref_pdf


def main():
    t0 = time.time()
    out_pdf = OUTPUTS / "Boss_100_Benchmark.pdf"
    out_json = OUTPUTS / "Boss_100_Diagnostics.json"

    with tempfile.TemporaryDirectory(prefix="boss100_tex_") as tmpdir:
        print("Compiling 100 standard paper LaTeX references via pdflatex...")
        ref_pdf_path = compile_latex_reference_pdf(BOSS_100, Path(tmpdir))
        ref_doc = fitz.open(str(ref_pdf_path))
        assert len(ref_doc) == len(BOSS_100), f"Expected {len(BOSS_100)} ref pages, got {len(ref_doc)}"
        print(f"  pdflatex compiled {len(ref_doc)} vector pages in {time.time() - t0:.2f}s!")

        bank = new_bank()
        rng = random.Random(CARD_SEED)

        PAGE_W, PAGE_H = 792.0, 612.0  # Landscape US Letter
        doc = fitz.open()

        results = []
        global_fallback_counts: Counter = Counter()
        parse_errors = []
        fallback_items = []
        total_strokes = 0

        hw_rect = fitz.Rect(20.0, 50.0, PAGE_W - 20.0, 314.0)
        tex_rect = fitz.Rect(20.0, 342.0, PAGE_W - 20.0, PAGE_H - 18.0)

        for idx, (domain, title, tex) in enumerate(BOSS_100):
            page = doc.new_page(width=PAGE_W, height=PAGE_H)
            bank.current_fallbacks = []

            rec: dict[str, Any] = {
                "id": idx + 1,
                "domain": domain,
                "title": title,
                "page": idx + 1,
                "status": "OK",
                "strokes": 0,
                "fallbacks": [],
                "error": None,
            }

            # Top title bar
            page.insert_text((20, 22), f"#{idx + 1:03d}/100  [{domain}]  {title}", fontsize=10.5, fontname="helv", color=(0.12, 0.20, 0.38))
            page.draw_line((20, 29), (PAGE_W - 20, 29), color=(0.78, 0.82, 0.88), width=0.8)

            # Section labels + horizontal mid divider
            page.insert_text((20, 42), "1. HANDWRITING", fontsize=7.5, fontname="helv", color=(0.42, 0.48, 0.58))
            page.draw_line((20, 324), (PAGE_W - 20, 324), color=(0.82, 0.85, 0.90), width=0.8)
            page.insert_text((20, 336), "2. STANDARD LATEX (pdflatex)", fontsize=7.5, fontname="helv", color=(0.42, 0.48, 0.58))

            # Render TOP HALF: Handwriting
            try:
                # Render unconstrained width first (max_width=3000) so we scale cleanly to full-bleed hw_rect!
                sts, bb, _ = layout_latex_line_texbox(
                    latex=tex,
                    start_x=0.0,
                    baseline_y=0.0,
                    bank=bank,
                    rng=rng,
                    fontsize=14.0,
                    max_width=3000.0,
                    box_final=False,
                    page_idx=idx,
                )
                scaled_sts, sf = scale_and_center_strokes(sts, bb, hw_rect)
                draw_strokes_vector_pdf(page, scaled_sts)

                fbs = sorted(set(bank.current_fallbacks))
                for fb in bank.current_fallbacks:
                    global_fallback_counts[fb] += 1
                rec["strokes"] = len(sts)
                rec["fallbacks"] = fbs
                total_strokes += len(sts)

                if fbs:
                    rec["status"] = "FALLBACK"
                    fallback_items.append(rec)

                badge = f"[OK | {len(sts)} strokes]" if not fbs else f"[FALLBACK: {', '.join(repr(x) for x in fbs[:5])}]"
                badge_col = (0.10, 0.46, 0.22) if not fbs else (0.76, 0.35, 0.05)
                page.insert_text((PAGE_W - 260, 22), badge[:56], fontsize=8.2, fontname="helv", color=badge_col)
            except Exception as e:
                err_msg = str(e).replace("\n", " ")[:220]
                rec["status"] = "ERROR"
                rec["error"] = err_msg
                parse_errors.append(rec)

                page.insert_text((PAGE_W - 120, 22), "[PARSE ERROR]", fontsize=8.8, fontname="helv", color=(0.78, 0.10, 0.10))
                page.draw_rect(fitz.Rect(24, 56, PAGE_W - 24, 304), color=(0.85, 0.25, 0.25), fill=(1.0, 0.95, 0.95), width=0.9)
                page.insert_textbox(
                    fitz.Rect(34, 68, PAGE_W - 34, 294),
                    f"PARSE ERROR:\n{err_msg}\n\nRAW LATEX:\n{tex}",
                    fontsize=8.5,
                    fontname="cour",
                    color=(0.55, 0.08, 0.08),
                )

            # Render BOTTOM HALF: Standard Publication LaTeX (exact vector fit to tex_rect)
            ref_r = ref_doc[idx].rect
            # Cap max enlargement at 2.2x so short formulas look natural while wide ones fill edge-to-edge
            ref_sf = min(tex_rect.width / max(1.0, ref_r.width), tex_rect.height / max(1.0, ref_r.height), 2.2)
            rw, rh = ref_r.width * ref_sf, ref_r.height * ref_sf
            dst_tex = fitz.Rect(
                tex_rect.x0 + 0.5 * (tex_rect.width - rw),
                tex_rect.y0 + 0.5 * (tex_rect.height - rh),
                tex_rect.x0 + 0.5 * (tex_rect.width + rw),
                tex_rect.y0 + 0.5 * (tex_rect.height + rh),
            )
            page.show_pdf_page(dst_tex, ref_doc, idx, keep_proportion=True)
            results.append(rec)

        ref_doc.close()
        save_pdf(doc, out_pdf)
        doc.close()

    n_ok = sum(1 for r in results if r["status"] == "OK")
    n_fb = sum(1 for r in results if r["status"] == "FALLBACK")
    n_err = sum(1 for r in results if r["status"] == "ERROR")
    report = {
        "total": 100,
        "ok": n_ok,
        "fallback": n_fb,
        "error": n_err,
        "total_strokes": total_strokes,
        "elapsed_sec": round(time.time() - t0, 2),
        "unique_fallback_symbols": dict(global_fallback_counts.most_common()),
        "parse_errors": [{"id": r["id"], "page": r["page"], "title": r["title"], "error": r["error"]} for r in parse_errors],
        "fallback_items": [{"id": r["id"], "page": r["page"], "title": r["title"], "fallbacks": r["fallbacks"]} for r in fallback_items],
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"DONE in {report['elapsed_sec']}s -> {out_pdf} (100 pages)")
    print(f"SCOREBOARD: OK={n_ok}, FALLBACK={n_fb}, ERROR={n_err}, TOTAL_STROKES={total_strokes}")


if __name__ == "__main__":
    main()
