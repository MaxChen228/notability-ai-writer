#!/usr/bin/env python3
"""
auto_label_route2.py — CURRENT Route 2 labeler: tiled vertical-stack Gemini Flash vision auto-labeler for 6D lines.

Renders clean white-background line images directly from data/route2_seq/trajectories_6d.npz in memory
(zero disk bloat), stacks 6 lines vertically with [0]..[5] badges into 1 image, and calls Gemini Flash
in parallel to produce exact ground-truth labels:
  {"kind": "en" | "zh" | "math" | "mixed" | "junk", "text": "<exact text or LaTeX>"}
Outputs:
  data/route2_seq/lines_labeled.jsonl (resumable)
  data/route2_seq/splits/{train,val,test}.jsonl (clean, junk-filtered ML splits!)
"""

import argparse
import base64
import io
import json
import math
import os
import random
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from notability_ai.paths import DATA


def load_env_key(env_file: str, key_names: tuple[str, ...]) -> str:
    for kn in key_names:
        if os.environ.get(kn):
            return os.environ[kn]
    env_p = Path.home() / ".secrets" / env_file
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().replace("export ", "")
            v = v.strip().strip('"').strip("'")
            if k in key_names and v:
                return v
    raise RuntimeError(f"{key_names[0]} not found in env or ~/.secrets/{env_file}")


def load_gemini_key() -> str:
    return load_env_key("gemini.env", ("GEMINI_API_KEY", "GOOGLE_API_KEY"))


def load_openai_key() -> str:
    return load_env_key("openai.env", ("OPENAI_API_KEY",))


def render_6d_line_image(seq_6d: np.ndarray, scale_y: float, target_w: int = 760, max_h: int = 120) -> Image.Image:
    xs = np.cumsum(seq_6d[:, 0]) * scale_y
    ys = np.cumsum(seq_6d[:, 1]) * scale_y
    ws = np.clip(seq_6d[:, 2], 0.45, 2.2)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw, bh = max(4.0, x1 - x0), max(4.0, y1 - y0)
    pad = 10.0
    sc = min((target_w - 2 * pad) / bw, (max_h - 2 * pad) / bh, 3.0)
    W = target_w
    H = max(44, min(max_h, int(math.ceil(bh * sc + 2 * pad))))
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    ox = pad
    oy = (H - bh * sc) * 0.5
    for i in range(len(seq_6d) - 1):
        if seq_6d[i, 4] > 0.5 or seq_6d[i, 5] > 0.5:
            continue  # pen-up jump
        p0 = (ox + (xs[i] - x0) * sc, oy + (ys[i] - y0) * sc)
        p1 = (ox + (xs[i + 1] - x0) * sc, oy + (ys[i + 1] - y0) * sc)
        w = max(1, int(round(0.65 * sc * 0.5 * (ws[i] + ws[i + 1]))))
        draw.line([p0, p1], fill=(0, 0, 0), width=w)
    return img


def stack_line_batch(batch: list[tuple[dict, np.ndarray]]) -> bytes:
    imgs = [render_6d_line_image(arr, rec["norm"]["scale_y"]) for rec, arr in batch]
    W = max(im.width for im in imgs) + 48
    H = sum(im.height + 10 for im in imgs) + 10
    canvas = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    y = 6
    for idx, im in enumerate(imgs):
        draw.rectangle([0, y, W - 1, y + im.height + 2], fill=(255, 255, 255), outline=(210, 210, 210))
        draw.text((8, y + 6), f"[{idx}]", fill=(20, 70, 220))
        canvas.paste(im, (42, y + 1))
        y += im.height + 10
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


PROMPT = """You are transcribing handwritten lines from an NTU engineering student's calculus, physics, and English/Traditional Chinese notes.
This image stacks numbered handwritten lines labeled [0], [1], ..., [N-1] on the left.
For EACH index, classify and transcribe:
- "kind": one of "en" (pure English), "zh" (Traditional Chinese), "math" (math equation/expression), "mixed" (text + math), or "junk" (diagram, table border, scribble, arrows only, illegible/crossed-out mess).
- "text": exact transcription. Use clean LaTeX for math expressions (no outer $ signs), exact Traditional Chinese for zh, exact English for en (preserve student abbreviations like "s.t.", "w.r.t.", "IVT"). If kind is "junk", set text to "".

Return ONLY a valid JSON object mapping string index "0".."N-1" to {"kind": ..., "text": ...}. No markdown."""


def _parse_retry_delay(err_str: str, default: float) -> float:
    m = re.search(r"retry(?:Delay| in)\D*(\d+(?:\.\d+)?)\s*s", err_str, re.I)
    if m:
        return max(default, float(m.group(1)) + 2.0)
    return default


def _call_vision_json(backend: str, model: str, png_bytes: bytes, prompt: str, client=None, openai_key: str = "") -> str:
    if backend == "openai":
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
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
    elif backend == "codex":
        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "batch.png"
            out_p = Path(td) / "out.txt"
            img_p.write_bytes(png_bytes)
            cmd = [
                "codex",
                "exec",
                "-m",
                model,
                "-c",
                'model_reasoning_effort="low"',
                "--ephemeral",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-i",
                str(img_p),
                "-o",
                str(out_p),
                prompt,
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if r.returncode != 0 or not out_p.exists():
                raise RuntimeError(f"codex exec failed (rc={r.returncode}): {r.stderr[-300:]}")
            return out_p.read_text(encoding="utf-8")
    else:
        from google.genai import types

        resp = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=png_bytes, mime_type="image/png"), prompt],
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
        )
        return resp.text or ""


def label_batch(
    backend: str,
    model: str,
    batch: list[tuple[dict, np.ndarray]],
    client=None,
    openai_key: str = "",
    max_retries: int = 5,
) -> list[dict]:
    png_bytes = stack_line_batch(batch)
    last_err = None
    for attempt in range(max_retries):
        try:
            txt = _call_vision_json(backend, model, png_bytes, PROMPT, client=client, openai_key=openai_key).strip()
            i0 = txt.find("{")
            mapping = json.JSONDecoder().raw_decode(txt[i0:])[0] if i0 >= 0 else {}
            out = []
            for idx, (rec, _) in enumerate(batch):
                val = mapping.get(str(idx))
                if isinstance(val, dict):
                    kind = str(val.get("kind", "junk"))
                    text = str(val.get("text", "")).strip()
                    out.append({**rec, "kind": kind, "label": text if kind != "junk" and text else None})
            return out
        except Exception as e:
            last_err = e
            es = str(e)
            if any(code in es for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "timed out")):
                wait_s = _parse_retry_delay(es, 12.0 * (2**attempt))
                print(f"    [rate-limit/transient] retry {attempt + 1}/{max_retries} after {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    raise last_err


def export_splits(labeled_path: Path, splits_dir: Path, seed: int = 42):
    splits_dir.mkdir(parents=True, exist_ok=True)
    clean = []
    with open(labeled_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") != "junk" and r.get("label"):
                clean.append(r)
    rng = random.Random(seed)
    rng.shuffle(clean)
    n = len(clean)
    n_train = int(n * 0.85)
    n_val = int(n * 0.10)
    splits = {"train": clean[:n_train], "val": clean[n_train : n_train + n_val], "test": clean[n_train + n_val :]}
    for name, rows in splits.items():
        with open(splits_dir / f"{name}.jsonl", "w", encoding="utf-8") as outf:
            for r in rows:
                outf.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {k: len(v) for k, v in splits.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=65, help="Number of stacked line batches to label (65 x 12 = 780 lines)")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--min-interval", type=float, default=4.5, help="Seconds between API calls (4.5s ~ 13.3 RPM < 15 RPM Free Tier)")
    ap.add_argument("--backend", choices=["gemini", "openai", "codex"], default="gemini")
    ap.add_argument("--model", type=str, default="gemini-flash-lite-latest")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    client = None
    openai_key = ""
    if args.backend == "gemini":
        from google import genai

        client = genai.Client(api_key=load_gemini_key())
    elif args.backend == "openai":
        openai_key = load_openai_key()
    seq_dir = DATA / "route2_seq"
    manifest_path = seq_dir / "lines_manifest.jsonl"
    npz = np.load(seq_dir / "trajectories_6d.npz")
    out_path = seq_dir / "lines_labeled.jsonl"

    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    pool = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] in done_ids or rec["id"] not in npz:
                continue
            # Prefer clean medium-length lines (10..140 strokes, good horizontal aspect)
            w = rec["bb"][2] - rec["bb"][0]
            h = max(1.0, rec["bb"][3] - rec["bb"][1])
            if 10 <= rec["num_strokes"] <= 140 and w / h >= 1.8:
                pool.append(rec)

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    target = pool[: args.batches * args.batch_size]
    batches = [[(r, npz[r["id"]]) for r in target[i : i + args.batch_size]] for i in range(0, len(target), args.batch_size)]
    print(
        f"Labeling {len(target)} Route 2 lines across {len(batches)} batches ({args.batch_size}/batch, interval={args.min_interval}s) using {args.model}...",
        flush=True,
    )

    kept = junk = errors = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed

    workers = max(1, args.workers)
    with open(out_path, "a", encoding="utf-8") as outf:
        if workers == 1:
            last_call_ts = 0.0

            def _iter():
                nonlocal last_call_ts
                for bi, b in enumerate(batches, 1):
                    el = time.monotonic() - last_call_ts
                    if last_call_ts > 0 and el < args.min_interval:
                        time.sleep(args.min_interval - el)
                    last_call_ts = time.monotonic()
                    try:
                        yield bi, label_batch(args.backend, args.model, b, client=client, openai_key=openai_key), None
                    except Exception as e:
                        yield bi, None, e

            results = _iter()
        else:
            ex = ThreadPoolExecutor(max_workers=workers)
            futs = {ex.submit(label_batch, args.backend, args.model, b, client, openai_key): bi for bi, b in enumerate(batches, 1)}

            def _iter2():
                for f in as_completed(futs):
                    try:
                        yield futs[f], f.result(), None
                    except Exception as e:
                        yield futs[f], None, e

            results = _iter2()
        for n, (bi, rows, err) in enumerate(results, 1):
            if err is not None:
                errors += 1
                print(f"  batch {bi} error: {err}", flush=True)
            else:
                for r in rows:
                    outf.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if r.get("label"):
                        kept += 1
                    else:
                        junk += 1
                outf.flush()
            if n % 10 == 0 or n == len(batches):
                print(f"  [{n}/{len(batches)}] kept={kept} junk={junk} errors={errors}", flush=True)

    split_stats = export_splits(out_path, seq_dir / "splits")
    print("EXPORTED ROUTE 2 SPLITS:", split_stats, flush=True)


if __name__ == "__main__":
    main()
