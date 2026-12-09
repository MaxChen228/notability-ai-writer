#!/usr/bin/env python3
"""
render_homework_ntb.py — Zero-API-Key Agent-Driven CLI for Notability Personal Handwriting!

Designed to be called by ANY AI agent (Claude / Gemini / Codex) via the `notability-handwrite` skill:
  1. `inspect <pdf> [--out-dir <dir>]`
       Detects every page's writable blank zones & inline blanks, renders page PNGs for the agent
       to read visually, and outputs structured JSON describing each zone's coordinates & line budget.
  2. `build <pdf> --plan <plan.json> --out <out.ntb> [--import-nb] [--title <title>]`
       Renders the agent's LaTeX plan using the user's 10x lossless Apple Pencil card
       (`data/penmark_card/personal_card.json`) with:
         - Rigid-body 2D collision-free fraction assembly (zero numerator/bar/denominator overlap)
         - Exact line-to-line vertical collision prevention (tall fractions never hit the next line)
         - Automatic zone-height fit guard (never overflows into the next printed exercise)
         - Optional direct cloud push via `notability files import ntb`
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import write_ntb
from notability_ai.pdf_layout import (
    detect_pdf_writable_regions,
    layout_latex_line_with_backend,
    shift_stroke_xy,
)
from notability_ai.renderer import render_ntb_page_hq
from notability_ai.route1_bank import LosslessPersonalBank


def sanitize_mathtext(s: str) -> str:
    s = s.strip().strip("$")
    for bad in (r"\left", r"\right", r"\displaystyle", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr"):
        s = s.replace(bad, "")
    return s


def cmd_inspect(args):
    pdf_path = Path(args.pdf).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (ROOT / "outputs" / f"inspect_{pdf_path.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = detect_pdf_writable_regions(str(pdf_path))
    doc = fitz.open(str(pdf_path))
    summary = {"pdf": str(pdf_path), "num_pages": len(regions), "pages": []}
    for reg in regions:
        pno = reg["page"]
        png_p = out_dir / f"page_{pno + 1}.png"
        doc[pno].get_pixmap(dpi=140).save(str(png_p))
        zones_out = []
        for zi, z in enumerate(reg["zones"]):
            zones_out.append({
                "zone_idx": zi,
                "x0": round(z["x0"], 1),
                "y0": round(z["y0"], 1),
                "x1": round(z["x1"], 1),
                "y1": round(z["y1"], 1),
                "height_pt": round(z["h"], 1),
                "recommended_max_lines": max(2, int(z["h"] // 34)),
                "after_text": z["after_text"],
            })
        summary["pages"].append({
            "page": pno + 1,
            "preview_png": str(png_p),
            "inline_blanks": list(reg["inline_blanks"].keys()),
            "zones": zones_out,
        })
    doc.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _layout_zone_lines(
    lines: List[str],
    zone: Dict[str, Any],
    placer,
    rng: random.Random,
    page_idx: int,
    fontsize: float,
    box_last: bool = False,
) -> tuple:
    """
    Layout all lines in a zone with strict line-to-line vertical collision prevention.
    Returns (strokes, final_bottom_y).
    """
    all_sts = []
    min_gap_y = 11.5  # minimum vertical whitespace between previous line bottom & next line top
    prev_bottom = zone["y0"] + 6.0
    cur_y = zone["y0"] + 22.0
    max_w = (zone["x1"] - zone["x0"]) - 12.0

    for li, raw in enumerate(lines):
        latex = sanitize_mathtext(raw)
        if not latex:
            continue
        is_box = bool(box_last and li == len(lines) - 1)
        sts, bb, _ = layout_latex_line_with_backend(
            latex=latex,
            start_x=zone["x0"] + 6.0,
            baseline_y=cur_y,
            glyph_placer=placer,
            rng=rng,
            fontsize=fontsize,
            max_width=max_w,
            x_spread=1.35,
            box_final=is_box,
            page_idx=page_idx,
        )
        # Strict line-to-line vertical clearance: if this line's top (bb[1]) comes too close
        # to the previous line's bottom, shift the ENTIRE line down cleanly!
        if bb[1] < prev_bottom + min_gap_y:
            dy = (prev_bottom + min_gap_y) - bb[1]
            sts = [shift_stroke_xy(s, 0.0, dy) for s in sts]
            bb = (bb[0], bb[1] + dy, bb[2], bb[3] + dy)
            cur_y += dy
        all_sts.extend(sts)
        prev_bottom = bb[3]
        cur_y = max(cur_y + fontsize * 1.95, prev_bottom + 20.0)

    return all_sts, prev_bottom


def cmd_build(args):
    pdf_path = Path(args.pdf).resolve()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    out_ntb = Path(args.out).resolve() if args.out else (ROOT / "outputs" / f"{pdf_path.stem}_Solved.ntb")
    out_ntb.parent.mkdir(parents=True, exist_ok=True)
    title = args.title or plan.get("title") or out_ntb.stem

    bank = LosslessPersonalBank(args.card, seed=args.seed)
    regions = detect_pdf_writable_regions(str(pdf_path))
    rng = random.Random(args.seed)

    all_strokes = []
    touched_pages = set()
    pages_plan = plan.get("pages", {})

    for p_str, p_obj in sorted(pages_plan.items(), key=lambda kv: int(kv[0])):
        pno = int(p_str) - 1
        if pno < 0 or pno >= len(regions):
            continue
        touched_pages.add(pno)
        zones = regions[pno]["zones"]
        placer = bank.make_glyph_placer(page_idx=pno)

        for z_str, z_spec in sorted(p_obj.get("zones", {}).items(), key=lambda kv: int(kv[0])):
            zi = int(z_str)
            if zi < 0 or zi >= len(zones):
                continue
            z = zones[zi]
            if isinstance(z_spec, list):
                lines, box_last, base_fs = z_spec, False, float(args.fontsize)
            else:
                lines = z_spec.get("lines", [])
                box_last = bool(z_spec.get("box_last", False))
                base_fs = float(z_spec.get("fontsize", args.fontsize))
            if not lines:
                continue

            # Auto-fit zone height: try base_fs, and if bottom overflows zone["y1"], gently scale down!
            chosen_sts = []
            for fs_try in (base_fs, base_fs * 0.88, base_fs * 0.78, base_fs * 0.68):
                sts, bottom_y = _layout_zone_lines(lines, z, placer, rng, pno, fontsize=fs_try, box_last=box_last)
                chosen_sts = sts
                if bottom_y <= z["y1"] - 4.0:
                    break
            all_strokes.extend(chosen_sts)

    info = write_ntb(str(out_ntb), str(pdf_path), title, all_strokes)
    previews = []
    for pno in sorted(touched_pages):
        prev = out_ntb.with_name(f"{out_ntb.stem}_p{pno + 1}.png")
        render_ntb_page_hq(str(out_ntb), str(pdf_path), pno, out_png=str(prev))
        previews.append(str(prev))

    result: Dict[str, Any] = {
        "ntb": str(out_ntb),
        "title": title,
        "num_strokes": info["num_strokes"],
        "previews": previews,
    }

    if args.import_nb:
        nb_bin = shutil.which("notability") or str(Path.home() / ".cargo" / "bin" / "notability")
        r = subprocess.run(
            [nb_bin, "files", "import", "ntb", str(out_ntb), "--title", title, "--format", "json"],
            capture_output=True, text=True, check=False,
        )
        if r.returncode == 0:
            result["notability_import"] = json.loads(r.stdout)
        else:
            result["notability_import_error"] = r.stderr.strip() or r.stdout.strip()

    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Zero-API-Key Agent CLI for Notability Personal Handwriting")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_i = sub.add_parser("inspect", help="Inspect PDF writable zones & render page PNGs")
    sp_i.add_argument("pdf")
    sp_i.add_argument("--out-dir", default="")
    sp_i.set_defaults(func=cmd_inspect)

    sp_b = sub.add_parser("build", help="Render agent LaTeX plan into native Notability .ntb")
    sp_b.add_argument("pdf")
    sp_b.add_argument("--plan", required=True, help="Path to JSON solution plan")
    sp_b.add_argument("--card", default=str(ROOT / "data" / "penmark_card" / "personal_card.json"))
    sp_b.add_argument("--out", default="")
    sp_b.add_argument("--title", default="")
    sp_b.add_argument("--fontsize", type=float, default=13.5)
    sp_b.add_argument("--seed", type=int, default=20261209)
    sp_b.add_argument("--import-nb", action="store_true", help="Upload directly to Notability Cloud via nb-cli")
    sp_b.set_defaults(func=cmd_build)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
