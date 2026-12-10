#!/usr/bin/env python3
"""
auto_label_route1.py — High-throughput Tiled Contact-Sheet VLM Auto-Labeler for Route 1 Lossless Bank!

Packs 40 real raw-Bezier glyph/short-word candidates onto each numbered 8x5 contact sheet PNG,
calls Gemini Flash Vision (using ~/.secrets/gemini.env) in parallel batches to label every cell
with exact character/symbol/short-ligature or null (if messy/broken/scribble), and builds:
    data/route1_bank/personal_bank_labeled.jsonl
Ready for zero-GPU, pixel-exact, size-matched Route 1 synthesis!
"""

import argparse
import io
import json
import os
import random
import re
import time
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image, ImageDraw

from notability_ai.paths import DATA


def load_gemini_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_p = Path.home() / ".secrets" / "gemini.env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().replace("export ", "")
            v = v.strip().strip('"').strip("'")
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                return v
    raise RuntimeError("GEMINI_API_KEY not found in env or ~/.secrets/gemini.env")


def render_contact_sheet(items: list[dict], cols: int = 10, rows: int = 6) -> bytes:
    cw, ch = 92, 96
    img = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for k, item in enumerate(items):
        r, c = divmod(k, cols)
        ox_c, oy_c = c * cw, r * ch
        draw.rectangle([ox_c, oy_c, ox_c + cw - 1, oy_c + ch - 1], outline=(215, 215, 215))
        draw.text((ox_c + 4, oy_c + 3), f"{k}", fill=(40, 80, 220))

        x0, y0, x1, y1 = item["bb"]
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        sc = min(64.0 / max(bw, 10.0), 60.0 / max(bh, 10.0))
        cx = ox_c + cw / 2.0
        cy = oy_c + 18 + (ch - 20) / 2.0
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        for st in item["strokes"]:
            sox, soy = st["ox"], st["oy"]
            sw = max(1.4, st["width"] * sc * 0.85)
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
                        draw.line([prev, (px, py)], fill=(0, 0, 0), width=max(1, int(round(rad * 2))))
                        prev = (px, py)
                    cur = p3
                    cur_w = w1
                elif cmd == "L" and cur is not None:
                    p1 = (cx + (sox + seg[1] - mx) * sc, cy + (soy + seg[2] - my) * sc)
                    draw.line([cur, p1], fill=(0, 0, 0), width=max(1, int(round(sw))))
                    cur = p1

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_prompt(cols: int, rows: int, count: int) -> str:
    return f"""You are labeling handwritten math/English/Chinese single-character or short-symbol glyphs cropped from an NTU engineering student's calculus & physics notes.
This image is a {cols}x{rows} numbered grid (cells 0 to {count - 1}, blue number in top-left of each cell).
For EACH cell index 0..{count - 1}, output the EXACT single character/symbol if it is a CLEAN, UNAMBIGUOUS standalone glyph:
- Digits: "0".."9"
- English letters (case-sensitive!): "a".."z", "A".."Z"
- Math symbols: "=", "+", "-", "(", ")", "[", "]", "{{", "}}", "|", "∫", "∞", "∑", "√", "⇒", "→", "≤", "≥", "≠", "±", "·", ",", ".", ":", "'", "#", "π", "θ", "α", "β", "γ", "λ", "μ", "ω", "Δ", "∂", "∇", "∈", "∀"
- Clean short 2-3 char ligatures ONLY if very clear: e.g. "dx", "dt", "ln", "sin", "cos", "tan", "lim", "By", "to", "in"
- Clean single Traditional Chinese character if unambiguous (e.g. "的", "為", "則", "解")
- Output null if the cell is messy, ambiguous, cut-off, crossed-out, a stray line, or a random fragment.

Return ONLY a valid JSON object mapping string index "0".."{count - 1}" to string label or null. No markdown, no explanation."""


def _parse_retry_delay(err_str: str, default: float) -> float:
    m = re.search(r"retry(?:Delay| in)\D*(\d+(?:\.\d+)?)\s*s", err_str, re.I)
    if m:
        return max(default, float(m.group(1)) + 2.0)
    return default


def label_sheet(
    client: genai.Client,
    model: str,
    items: list[dict],
    cols: int = 10,
    rows: int = 6,
    max_retries: int = 5,
) -> list[dict]:
    png_bytes = render_contact_sheet(items, cols=cols, rows=rows)
    prompt = build_prompt(cols, rows, len(items))
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            txt = (resp.text or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            mapping = json.loads(m.group(0)) if m else {}
            labeled = []
            for k, item in enumerate(items):
                lbl = mapping.get(str(k))
                if isinstance(lbl, str):
                    lbl = lbl.strip()
                    if 1 <= len(lbl) <= 4:
                        labeled.append({**item, "label": lbl})
            return labeled
        except Exception as e:
            last_err = e
            es = str(e)
            if any(code in es for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500")):
                wait_s = _parse_retry_delay(es, 12.0 * (2**attempt))
                print(f"    [rate-limit/transient] retry {attempt + 1}/{max_retries} after {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    raise last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", type=int, default=45, help="Number of contact sheets to label (45 x 60 = 2700 glyphs)")
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--min-interval", type=float, default=4.5, help="Seconds between API calls (4.5s ~ 13.3 RPM < 15 RPM Free Tier)")
    ap.add_argument("--model", type=str, default="gemini-flash-lite-latest", help="Gemini vision model")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    api_key = load_gemini_key()
    client = genai.Client(api_key=api_key)

    cand_path = DATA / "route1_bank" / "glyph_candidates.jsonl"
    out_path = DATA / "route1_bank" / "personal_bank_labeled.jsonl"

    # Load already-labeled IDs for resumability
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    # Prefer clean university calculus/physics/math/English notes (balanced sample across notes!)
    pool = []
    with open(cand_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] in done_ids:
                continue
            if 5.0 <= max(rec["w"], rec["h"]) <= 42.0 and 1 <= len(rec["strokes"]) <= 3:
                pool.append(rec)

    per_sheet = args.cols * args.rows
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    target = pool[: args.sheets * per_sheet]
    batches = [target[i : i + per_sheet] for i in range(0, len(target), per_sheet)]
    print(
        f"Labeling {len(target)} glyph candidates across {len(batches)} sheets ({args.cols}x{args.rows}={per_sheet}/sheet, interval={args.min_interval}s) using {args.model}...",
        flush=True,
    )

    total_kept = 0
    errors = 0
    last_call_ts = 0.0
    with open(out_path, "a", encoding="utf-8") as outf:
        for bi, b in enumerate(batches, 1):
            elapsed = time.monotonic() - last_call_ts
            if last_call_ts > 0 and elapsed < args.min_interval:
                time.sleep(args.min_interval - elapsed)
            last_call_ts = time.monotonic()
            try:
                kept = label_sheet(client, args.model, b, cols=args.cols, rows=args.rows)
                for rec in kept:
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                outf.flush()
                total_kept += len(kept)
            except Exception as e:
                errors += 1
                print(f"  sheet {bi} error: {e}", flush=True)
            if bi % 5 == 0 or bi == len(batches):
                print(f"  [{bi}/{len(batches)}] kept={total_kept} errors={errors}", flush=True)

    # Print bank coverage summary
    from collections import Counter

    counts = Counter()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                counts[json.loads(line)["label"]] += 1
    print(f"TOTAL LABELED GLYPHS IN BANK: {sum(counts.values())} across {len(counts)} unique symbols!")
    print("Top 35 symbols:", counts.most_common(35))


if __name__ == "__main__":
    main()
