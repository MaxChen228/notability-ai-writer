#!/usr/bin/env python3
"""
ingest_template_ntb.py — Zero-OCR deterministic geometric extractor for the filled 10x Notability Template!

Reads your filled `Personal_Handwriting_Template_10x.ntb`, maps every live Apple Pencil stroke
directly to its exact `(page, row, col)` box using `data/penmark_card/template_spec.json`,
preserves 100% lossless native cubic Bezier segments + per-point pressure `w`, and stores the
EXACT typographic anchor (`baseline_y`, `x_height_pt`, `cap_height_pt`) for every variant!

Merges seamlessly into `data/penmark_card/personal_card.json` (hand-filled template variants
take priority; any unfilled symbol falls back to the auto-curated card so partial fills work immediately!).
"""
import argparse
from collections import defaultdict
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import read_ntb
from notability_ai.renderer import stroke_bbox
from build_penmark_card import render_card_sheet  # noqa: E402


AUTO_REPLACE_MIN = 6  # a practice fill with at least this many variants replaces the symbol's old variants
KEEP = 10


def ingest_filled_template(ntb_path: Path, spec_path: Path, card_path: Path, sheet_png: Path, merge: str = "replace",
                           id_prefix: str = "tpl"):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    cells_by_page: Dict[int, List[dict]] = defaultdict(list)
    for cell in spec["cells"]:
        cells_by_page[cell["page"]].append(cell)

    res = read_ntb(str(ntb_path))
    live = res["live_strokes"]
    print(f"Read {len(live)} live Apple Pencil strokes from {ntb_path.name}")

    # Assign each stroke to the cell containing its bounding-box center (with 2pt grace margin)
    cell_strokes: Dict[tuple, List[dict]] = defaultdict(list)
    unassigned = 0
    for st in live:
        r, g, b, a = st["rgba"]
        if a < 180 or st["width"] > 4.0:
            continue  # skip highlighters
        pno = st["page"][2]
        bb = stroke_bbox(st)
        cx = 0.5 * (bb[0] + bb[2])
        cy = 0.5 * (bb[1] + bb[3])
        matched = None
        for cell in cells_by_page.get(pno, []):
            x0, y0, x1, y1 = cell["bbox"]
            if (x0 - 2.0) <= cx <= (x1 + 2.0) and (y0 - 2.0) <= cy <= (y1 + 2.0):
                matched = cell
                break
        if matched is not None:
            key = (pno, matched["row"], matched["col"])
            cell_strokes[key].append(st)
        else:
            unassigned += 1

    # Convert each filled cell into a lossless calibrated glyph variant
    template_symbols: Dict[str, List[dict]] = defaultdict(list)
    x_height_guide = float(spec["x_height_pt"])
    cap_height_guide = float(spec["cap_height_pt"])

    for cell in spec["cells"]:
        key = (cell["page"], cell["row"], cell["col"])
        sts = cell_strokes.get(key)
        if not sts:
            continue
        bbs = [stroke_bbox(s) for s in sts]
        gx0 = min(b[0] for b in bbs)
        gy0 = min(b[1] for b in bbs)
        gx1 = max(b[2] for b in bbs)
        gy1 = max(b[3] for b in bbs)
        if max(gx1 - gx0, gy1 - gy0) < 1.2:
            continue
        rec = {
            "id": f"{id_prefix}_p{cell['page']}_r{cell['row']}_c{cell['col']}",
            "source": "hand_template",
            "label": cell["symbol"],
            "bb": [round(gx0, 3), round(gy0, 3), round(gx1, 3), round(gy1, 3)],
            "w": round(gx1 - gx0, 3),
            "h": round(gy1 - gy0, 3),
            # Exact physical typographic anchors from the 4-line guide!
            "y_baseline": cell["y_baseline"],
            "x_height_guide": x_height_guide,
            "cap_height_guide": cap_height_guide,
            "strokes": [
                {
                    "ox": round(float(s["ox"]), 3),
                    "oy": round(float(s["oy"]), 3),
                    "width": round(float(s["width"]), 4),
                    "dur_ms": int(s.get("dur_ms", 160)),
                    "segs": [[c[0]] + [round(float(v), 3) for v in c[1:]] for c in s["segs"]],
                }
                for s in sts
            ],
        }
        template_symbols[cell["symbol"]].append(rec)

    # Load existing auto-curated card as fallback for any unfilled symbols
    merged: Dict[str, List[dict]] = {}
    if card_path.exists():
        old = json.loads(card_path.read_text(encoding="utf-8"))
        for sym, vlist in old.get("symbols", {}).items():
            merged[sym] = vlist

    # replace: filled variants override the symbol's old ones (master template).
    # auto (practice sheets): a substantial fill replaces; a partial fill is added in front of the old variants.
    for sym, vlist in template_symbols.items():
        if merge == "auto" and len(vlist) < AUTO_REPLACE_MIN:
            new_ids = {v["id"] for v in vlist}
            merged[sym] = (vlist + [v for v in merged.get(sym, []) if v["id"] not in new_ids])[:KEEP]
        else:
            merged[sym] = vlist

    x_hs = [v["h"] for ch in "acemnorsuvwx" for v in merged.get(ch, [])]
    med_x_h = float(sorted(x_hs)[len(x_hs) // 2]) if x_hs else x_height_guide

    card_obj = {
        "version": 2,
        "source": "hand_template_merged",
        "median_x_height": round(med_x_h, 3),
        "x_height_guide": x_height_guide,
        "cap_height_guide": cap_height_guide,
        "symbols": merged,
    }
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(json.dumps(card_obj, ensure_ascii=False), encoding="utf-8")
    render_card_sheet(merged, sheet_png)

    filled_cells = sum(len(v) for v in template_symbols.values())
    print(f"Extracted {filled_cells} hand-filled glyphs across {len(template_symbols)} symbols (unassigned strokes: {unassigned})")
    print(f"Merged card total: {len(merged)} symbols ({sum(len(v) for v in merged.values())} lossless variants) -> {card_path}")
    print(f"Updated visual sheet -> {sheet_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ntb", help="Path to your filled Personal_Handwriting_Template_10x.ntb")
    ap.add_argument("--spec", default=str(ROOT / "data" / "penmark_card" / "template_spec.json"))
    ap.add_argument("--card", default=str(ROOT / "data" / "penmark_card" / "personal_card.json"))
    ap.add_argument("--sheet", default=str(ROOT / "data" / "penmark_card" / "personal_card_sheet.png"))
    ap.add_argument("--merge", choices=["replace", "auto"], default="replace")
    ap.add_argument("--id-prefix", default="tpl", help="variant id prefix; distinct per template so ids never collide")
    args = ap.parse_args()
    ingest_filled_template(Path(args.ntb), Path(args.spec), Path(args.card), Path(args.sheet), args.merge, args.id_prefix)


if __name__ == "__main__":
    main()
