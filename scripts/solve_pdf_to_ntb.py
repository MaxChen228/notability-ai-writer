#!/usr/bin/env python3
"""
solve_pdf_to_ntb.py — One-Click Blank Homework PDF -> Solved Native Handwritten Notability .ntb!

Pipeline:
  1. Detects writable blank zones on every page of the input PDF (`detect_pdf_writable_regions`).
  2. Renders each page (140 DPI PNG) and asks `gpt-6-luna` to solve every exercise cleanly,
     returning concise step-by-step matplotlib-mathtext-compatible LaTeX lines sized to fit each zone.
  3. Renders every line with your Penmark-grade lossless Apple Pencil card (`personal_card.json`),
     collision-free 2D math layout, right-margin auto-fit, and subtle humanization.
  4. Writes a Mac & iPad Notability-verified `.ntb` + page preview PNGs!
"""
import argparse
import base64
import json
import os
import random
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import write_ntb
from notability_ai.pdf_layout import detect_pdf_writable_regions, layout_latex_line_with_backend
from notability_ai.renderer import render_ntb_page_hq
from notability_ai.route1_bank import LosslessPersonalBank


def load_openai_key() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    env_p = Path.home() / ".secrets" / "openai.env"
    for line in env_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if k.strip().replace("export ", "") == "OPENAI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY not found in env or ~/.secrets/openai.env")


def solve_page_with_llm(api_key: str, model: str, page_png: bytes, zones: List[dict], page_idx: int) -> Dict[int, List[str]]:
    if not zones:
        return {}
    zone_desc = "\n".join(
        f"- Zone {zi}: height={int(z['h'])}pt (fits ~{max(2, int(z['h'] // 34))} lines), directly below: {z['after_text']!r}"
        for zi, z in enumerate(zones)
    )
    prompt = f"""You are an NTU engineering honor student solving page {page_idx + 1} of a math/engineering worksheet.
Blank writable zones detected on this page:
{zone_desc}

For EACH zone index "0".."N-1", write a concise, mathematically 100% CORRECT step-by-step solution that fits comfortably inside that zone's line budget.
STRICT FORMATTING RULES (must parse cleanly in matplotlib mathtext):
- Output ONLY pure math/LaTeX strings (NO outer $ signs, NO \\begin{{...}}/\\end{{...}} environments, NO \\text{{}} with Chinese, NO \\left/\\right — use plain ( ) [ ] \\{{ \\}}).
- Keep each line <= 65 characters so it fits nicely across the page width without shrinking too small.
- Use standard commands supported by matplotlib mathtext: \\frac{{a}}{{b}}, \\int_a^b, \\sum_{{k=0}}^n, \\sqrt{{x}}, \\sin, \\cos, \\ln, \\lim_{{x \\to 0}}, \\infty, \\Rightarrow, \\to, \\leq, \\geq, \\pm, \\cdot, Greek letters (\\alpha, \\theta, \\pi, ...).
- For short English lead-in words inside math, use \\mathrm{{By\\ IBP:}} or keep it pure symbolic math like `(a)\\ L\\{{y'(t)\\}} = ...`.

Return ONLY valid JSON: {{"zones": {{"0": ["line1", "line2", ...], "1": [...]}}}}"""

    b64 = base64.b64encode(page_png).decode("ascii")
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        txt = body["choices"][0]["message"]["content"]
        i0 = txt.find("{")
        obj = json.JSONDecoder().raw_decode(txt[i0:])[0] if i0 >= 0 else {}
    out = {}
    for k, lines in obj.get("zones", {}).items():
        if str(k).isdigit() and isinstance(lines, list):
            out[int(k)] = [str(x).strip() for x in lines if str(x).strip()]
    return out


def sanitize_mathtext(s: str) -> str:
    s = s.strip().strip("$")
    for bad in (r"\left", r"\right", r"\displaystyle", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr"):
        s = s.replace(bad, "")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="Blank homework/worksheet PDF path")
    ap.add_argument("--card", default=str(ROOT / "data" / "penmark_card" / "personal_card.json"))
    ap.add_argument("--out", default="", help="Output .ntb path (defaults to outputs/<pdf_stem>_Solved.ntb)")
    ap.add_argument("--pages", default="1", help="1-based page list e.g. '1' or '1,2' or 'all'")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    out_ntb = Path(args.out) if args.out else (ROOT / "outputs" / f"{pdf_path.stem}_Solved.ntb")
    out_ntb.parent.mkdir(parents=True, exist_ok=True)

    api_key = load_openai_key()
    bank = LosslessPersonalBank(args.card, seed=args.seed)
    print(f"Loaded personal card: {sum(len(v) for v in bank.bank.values())} lossless variants across {len(bank.bank)} symbols")

    regions = detect_pdf_writable_regions(str(pdf_path))
    if args.pages.lower() == "all":
        target_pages = list(range(len(regions)))
    else:
        target_pages = [int(x.strip()) - 1 for x in args.pages.split(",") if x.strip().isdigit()]

    doc = fitz.open(str(pdf_path))
    rng = random.Random(args.seed)
    all_strokes = []

    for pno in target_pages:
        if pno < 0 or pno >= len(regions):
            continue
        zones = regions[pno]["zones"]
        print(f"Page {pno + 1}: {len(zones)} writable zones detected -> solving with {args.model}...", flush=True)
        png_bytes = doc[pno].get_pixmap(dpi=140).tobytes("png")
        sols = solve_page_with_llm(api_key, args.model, png_bytes, zones, pno)

        placer = bank.make_glyph_placer(page_idx=pno)
        for zi, z in enumerate(zones):
            lines = sols.get(zi, [])
            if not lines:
                continue
            cur_y = z["y0"] + 24.0
            avail_h = z["y1"] - z["y0"] - 16.0
            step_y = min(34.0, max(24.0, avail_h / max(1, len(lines))))
            for li, raw_latex in enumerate(lines):
                latex = sanitize_mathtext(raw_latex)
                if cur_y > z["y1"] - 10.0:
                    break
                try:
                    sts, bb, bh = layout_latex_line_with_backend(
                        latex=latex,
                        start_x=z["x0"] + 6.0,
                        baseline_y=cur_y,
                        glyph_placer=placer,
                        rng=rng,
                        fontsize=14.0,
                        max_width=(z["x1"] - z["x0"]) - 12.0,
                        box_final=(li == len(lines) - 1),
                        page_idx=pno,
                    )
                    all_strokes.extend(sts)
                    cur_y = max(cur_y + step_y, bb[3] + 18.0)
                except Exception as e:
                    print(f"  [warn] skipped unparseable line {latex!r}: {e}")
    doc.close()

    info = write_ntb(str(out_ntb), str(pdf_path), out_ntb.stem, all_strokes)
    print(f"WROTE {info['num_strokes']} lossless Apple Pencil strokes -> {out_ntb}")
    for pno in target_pages:
        prev = out_ntb.with_name(f"{out_ntb.stem}_p{pno + 1}.png")
        render_ntb_page_hq(str(out_ntb), str(pdf_path), pno, out_png=str(prev))
        print(f"  Preview p{pno + 1} -> {prev}")


if __name__ == "__main__":
    main()
