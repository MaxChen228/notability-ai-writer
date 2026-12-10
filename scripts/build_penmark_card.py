#!/usr/bin/env python3
"""
build_penmark_card.py — Automatically mine & curate a Penmark-grade Virtual Handwriting Card
from the user's existing 391k lossless Apple Pencil Bezier glyphs + 7.5k labeled lines!

Zero manual template writing needed:
  Phase 1 (Targeted Mining): Finds exact (note, page) pairs in lines_labeled.jsonl that contain
      scarce/missing symbols (e.g. ∑, β, ω, ε, K, {, }, π, ∂, ∇), extracts lossless candidates
      strictly from those pages, and labels them via gpt-6-luna (parallel).
  Phase 2 (Art-Director Curation): For EVERY core symbol (106 symbols: a-z, A-Z, 0-9, math, Greek),
      renders a uniform-scale numbered contact sheet of up to 36 real candidates and asks gpt-6-luna
      to cherry-pick ONLY the top 5 cleanest, most legible, stylistically consistent variants
      (100% rejecting mislabels like 'D'-as-'0' or '7'-as-'2' and messy scribbles).
  Phase 3 (Output): Writes `data/penmark_card/personal_card.json` (lossless raw Bezier + calibrated
      height/baseline stats) AND renders `personal_card_sheet.png` for instant visual inspection!
"""

import argparse
import base64
import io
import json
import os
import random
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw

from notability_ai.paths import DATA, PENMARK

CORE_SYMBOLS = (
    list("abcdefghijklmnopqrstuvwxyz")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("0123456789")
    + list("=+-()[]{}|/<>,.:'!*")
    + ["∫", "∞", "∑", "√", "⇒", "→", "≤", "≥", "≠", "±", "·"]
    + ["π", "θ", "α", "β", "γ", "λ", "μ", "ω", "Δ", "∂", "∇", "σ", "φ", "ε"]
)

LATEX_HINTS = {
    "∑": r"\sum",
    "∫": r"\int",
    "∞": r"\infty",
    "√": r"\sqrt",
    "⇒": r"\Rightarrow",
    "→": r"\to",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "±": r"\pm",
    "·": r"\cdot",
    "π": r"\pi",
    "θ": r"\theta",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ω": r"\omega",
    "Δ": r"\Delta",
    "∂": r"\partial",
    "∇": r"\nabla",
    "σ": r"\sigma",
    "φ": r"\phi",
    "ε": r"\epsilon",
}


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


def call_openai_vision_json(api_key: str, model: str, png_bytes: bytes, prompt: str, max_retries: int = 4) -> dict:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=data,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                txt = body["choices"][0]["message"]["content"]
                i0 = txt.find("{")
                return json.JSONDecoder().raw_decode(txt[i0:])[0] if i0 >= 0 else {}
        except Exception as e:
            last_err = e
            time.sleep(3.0 * (attempt + 1))
    raise last_err


def draw_glyph_in_box(draw: ImageDraw.ImageDraw, item: dict, ox_c: int, oy_c: int, cw: int, ch: int, fixed_scale: float = 0.0, color=(0, 0, 0)):
    x0, y0, x1, y1 = item["bb"]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    if fixed_scale > 0:
        sc = min(fixed_scale, (cw - 14.0) / bw, (ch - 26.0) / bh)
    else:
        sc = min((cw - 18.0) / max(bw, 8.0), (ch - 28.0) / max(bh, 8.0))
    cx = ox_c + cw / 2.0
    cy = oy_c + 18 + (ch - 20) / 2.0
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    for st in item["strokes"]:
        sox, soy = st["ox"], st["oy"]
        sw = max(1.4, st["width"] * sc * 0.88)
        cur = None
        cur_w = 1.0
        for seg in st["segs"]:
            cmd = seg[0]
            if cmd == "M":
                cur = (cx + (sox + seg[1] - mx) * sc, cy + (soy + seg[2] - my) * sc)
                cur_w = seg[3] if 0.2 < seg[3] < 5.0 else 1.2
            elif cmd == "C" and cur is not None:
                p0 = cur
                p1 = (cx + (sox + seg[1] - mx) * sc, cy + (soy + seg[2] - my) * sc)
                p2 = (cx + (sox + seg[3] - mx) * sc, cy + (soy + seg[4] - my) * sc)
                p3 = (cx + (sox + seg[5] - mx) * sc, cy + (soy + seg[6] - my) * sc)
                w0, w1 = cur_w, (seg[7] if 0.2 < seg[7] < 5.0 else 1.2)
                prev = p0
                for step in range(1, 7):
                    t = step / 6.0
                    mt = 1.0 - t
                    px = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
                    py = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
                    rad = max(0.7, sw * 0.5 * (w0 * mt + w1 * t))
                    draw.line([prev, (px, py)], fill=color, width=max(1, int(round(rad * 2))))
                    prev = (px, py)
                cur = p3
                cur_w = w1
            elif cmd == "L" and cur is not None:
                p1 = (cx + (sox + seg[1] - mx) * sc, cy + (soy + seg[2] - my) * sc)
                draw.line([cur, p1], fill=color, width=max(1, int(round(sw))))
                cur = p1


def render_grid(items: list[dict], cols: int, rows: int, cw: int = 92, ch: int = 96, fixed_scale: float = 0.0) -> bytes:
    img = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for k, item in enumerate(items):
        r, c = divmod(k, cols)
        ox_c, oy_c = c * cw, r * ch
        draw.rectangle([ox_c, oy_c, ox_c + cw - 1, oy_c + ch - 1], outline=(215, 215, 215))
        draw.text((ox_c + 4, oy_c + 3), str(k), fill=(30, 80, 220))
        draw_glyph_in_box(draw, item, ox_c, oy_c, cw, ch, fixed_scale=fixed_scale)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def targeted_mine_scarce(api_key: str, model: str, bank_path: Path, scarce: list[str], max_sheets: int = 25, workers: int = 8):
    if not scarce:
        return
    print(f"Phase 1: Targeted mining for {len(scarce)} scarce symbols: {scarce}", flush=True)
    # Find (note, page) pairs in lines_labeled.jsonl that contain any scarce symbol!
    target_pages = set()
    lines_p = DATA / "route2_seq" / "lines_labeled.jsonl"
    if lines_p.exists():
        for l in open(lines_p, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            lbl = r.get("label") or ""
            if not lbl:
                continue
            for sym in scarce:
                hint = LATEX_HINTS.get(sym, sym)
                if hint in lbl:
                    target_pages.add((r["note"], r["page"]))
                    break
    print(f"  Found {len(target_pages)} target (note, page) pairs containing scarce symbols", flush=True)

    done_ids = set()
    if bank_path.exists():
        for l in open(bank_path, encoding="utf-8"):
            if l.strip():
                done_ids.add(json.loads(l)["id"])

    pool = []
    cand_path = DATA / "route1_bank" / "glyph_candidates.jsonl"
    with open(cand_path, encoding="utf-8") as f:
        for l in f:
            rec = json.loads(l)
            if rec["id"] in done_ids:
                continue
            if (rec["note"], rec["page"]) in target_pages:
                if 2.5 <= max(rec["w"], rec["h"]) <= 44.0 and 1 <= len(rec["strokes"]) <= 4:
                    pool.append(rec)

    random.Random(123).shuffle(pool)
    per_sheet = 60
    batches = [pool[i : i + per_sheet] for i in range(0, min(len(pool), max_sheets * per_sheet), per_sheet)]
    print(f"  Labeling {sum(len(b) for b in batches)} targeted candidates across {len(batches)} sheets...", flush=True)

    mine_prompt = """You are labeling handwritten math/English single-character glyphs from a 10x6 numbered grid (cells 0..59, blue index top-left).
For EACH cell 0..59, output the EXACT single character/symbol ONLY if it is clean and unambiguous:
- Digits "0".."9", English "a".."z", "A".."Z"
- Math & Greek: "=", "+", "-", "(", ")", "[", "]", "{", "}", "|", "/", "<", ">", ",", ".", ":", "'", "!", "*", "∫", "∞", "∑", "√", "⇒", "→", "≤", "≥", "≠", "±", "·", "π", "θ", "α", "β", "γ", "λ", "μ", "ω", "Δ", "∂", "∇", "σ", "φ", "ε"
- Output null if messy, ambiguous, crossed-out, or a fragment.
Return ONLY valid JSON mapping "0".."59" to string or null."""

    added = 0
    with open(bank_path, "a", encoding="utf-8") as outf:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(call_openai_vision_json, api_key, model, render_grid(b, 10, 6), mine_prompt): b for b in batches}
            for bi, fut in enumerate(as_completed(futs), 1):
                b = futs[fut]
                try:
                    mapping = fut.result()
                    for k, item in enumerate(b):
                        lbl = mapping.get(str(k))
                        if isinstance(lbl, str) and 1 <= len(lbl.strip()) <= 2:
                            outf.write(json.dumps({**item, "label": lbl.strip()}, ensure_ascii=False) + "\n")
                            added += 1
                    outf.flush()
                except Exception as e:
                    print(f"  mine sheet {bi} err: {e}", flush=True)
    print(f"  Phase 1 added {added} targeted labeled glyphs!", flush=True)


def curate_symbol(api_key: str, model: str, sym: str, cands: list[dict], top_k: int = 5) -> tuple[str, list[dict]]:
    if not cands:
        return sym, []

    # Deduplicate and prefer clean university-note stroke widths (~0.45..1.05 pt)
    def width_score(rec):
        ws = [s.get("width", 0.6) for s in rec["strokes"]]
        avg_w = sum(ws) / max(1, len(ws))
        return abs(avg_w - 0.62)

    pool = sorted(cands, key=width_score)[:36]
    if len(pool) <= 3:
        # Still verify they actually match `sym`!
        pass

    cols = min(6, len(pool))
    rows = (len(pool) + cols - 1) // cols
    png = render_grid(pool, cols, rows, cw=96, ch=100, fixed_scale=3.2)

    prompt = f"""You are a strict typography art director curating a personal handwriting font card (like Penmark).
Target symbol: {json.dumps(sym, ensure_ascii=False)}
The image shows {len(pool)} candidate handwritten samples (numbered 0..{len(pool) - 1} in blue), all drawn at the SAME physical scale.
Select up to {top_k} indices that:
1. Are 100% UNAMBIGUOUSLY the exact symbol {json.dumps(sym, ensure_ascii=False)} (strictly REJECT any mislabeled lookalikes, e.g. reject 'D' if target is '0', reject '7' if target is '2', reject wrong case!).
2. Are neat, crisp, well-formed, and stylistically consistent with each other in size, slant, and stroke weight.
3. Have NO stray dots, NO cut-off strokes, and NO messy overlaps.

Return ONLY valid JSON: {{"selected": [int, ...]}} ordered from BEST to GOOD (empty list if none are clean)."""

    res = call_openai_vision_json(api_key, model, png, prompt)
    sel = res.get("selected", [])
    chosen = []
    seen = set()
    for idx in sel:
        if isinstance(idx, int) and 0 <= idx < len(pool) and idx not in seen:
            seen.add(idx)
            chosen.append(pool[idx])
            if len(chosen) >= top_k:
                break
    return sym, chosen


def render_card_sheet(card: dict[str, list[dict]], out_png: Path):
    syms = [s for s in CORE_SYMBOLS if card.get(s)]
    cols = 10
    rows = (len(syms) + cols - 1) // cols
    cw, ch = 152, 74
    img = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for idx, sym in enumerate(syms):
        r, c = divmod(idx, cols)
        ox, oy = c * cw, r * ch
        draw.rectangle([ox, oy, ox + cw - 1, oy + ch - 1], outline=(210, 210, 210))
        draw.rectangle([ox, oy, ox + 28, oy + ch - 1], fill=(242, 246, 255), outline=(210, 210, 210))
        draw.text((ox + 7, oy + 26), sym, fill=(20, 60, 180))
        variants = card[sym][:4]
        vw = (cw - 30) // 4
        for vi, v in enumerate(variants):
            draw_glyph_in_box(draw, v, ox + 30 + vi * vw, oy + 2, vw, ch - 4, fixed_scale=2.2, color=(15, 15, 15))
    img.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mine-sheets", type=int, default=20)
    ap.add_argument("--skip-mine", action="store_true")
    args = ap.parse_args()

    api_key = load_openai_key()
    bank_path = DATA / "route1_bank" / "personal_bank_labeled.jsonl"
    out_dir = PENMARK
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check current counts
    counts = Counter()
    if bank_path.exists():
        for l in open(bank_path, encoding="utf-8"):
            if l.strip():
                counts[json.loads(l)["label"]] += 1

    scarce = [s for s in CORE_SYMBOLS if counts[s] < 6]
    if not args.skip_mine and scarce:
        targeted_mine_scarce(api_key, args.model, bank_path, scarce, max_sheets=args.mine_sheets, workers=args.workers)

    # Reload full bank grouped by symbol
    by_sym: dict[str, list[dict]] = defaultdict(list)
    seen_ids = set()
    for l in open(bank_path, encoding="utf-8"):
        if not l.strip():
            continue
        rec = json.loads(l)
        if rec["id"] in seen_ids:
            continue
        seen_ids.add(rec["id"])
        lbl = rec.get("label")
        if lbl in CORE_SYMBOLS:
            by_sym[lbl].append(rec)

    print(f"Phase 2: Art-director visual curation of {len(CORE_SYMBOLS)} core symbols with {args.model}...", flush=True)
    card: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(curate_symbol, api_key, args.model, sym, by_sym[sym], args.top_k): sym for sym in CORE_SYMBOLS if by_sym[sym]}
        done = 0
        for fut in as_completed(futs):
            done += 1
            sym = futs[fut]
            try:
                _, chosen = fut.result()
                if chosen:
                    card[sym] = chosen
            except Exception as e:
                print(f"  curate {sym!r} err: {e}", flush=True)
            if done % 20 == 0 or done == len(futs):
                print(f"  [{done}/{len(futs)}] curated symbols={len(card)} total_variants={sum(len(v) for v in card.values())}", flush=True)

    # Compute global x-height from curated lowercase a,c,e,m,n,o,r,s,u,v,w,x
    x_hs = [v["h"] for ch in "acemnorsuvwx" for v in card.get(ch, [])]
    med_x_h = float(sorted(x_hs)[len(x_hs) // 2]) if x_hs else 11.0

    card_obj = {
        "version": 1,
        "curator_model": args.model,
        "median_x_height": round(med_x_h, 3),
        "symbols": card,
    }
    out_json = out_dir / "personal_card.json"
    out_json.write_text(json.dumps(card_obj, ensure_ascii=False), encoding="utf-8")
    out_png = out_dir / "personal_card_sheet.png"
    render_card_sheet(card, out_png)
    missing = [s for s in CORE_SYMBOLS if not card.get(s)]
    print(
        f"DONE! Curated {len(card)}/{len(CORE_SYMBOLS)} symbols ({sum(len(v) for v in card.values())} museum-grade Bezier variants), median_x_h={med_x_h:.2f}"
    )
    print(f"Missing ({len(missing)}): {missing}")
    print(f"Card JSON -> {out_json}")
    print(f"Visual Sheet -> {out_png}")


if __name__ == "__main__":
    main()
