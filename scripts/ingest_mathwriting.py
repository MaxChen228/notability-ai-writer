#!/usr/bin/env python3
"""
ingest_mathwriting.py — Zero-disk-bloat streaming InkML parser for Google MathWriting (2024).

Streams human-written expressions (`train/*.inkml` + `valid/*.inkml`, skipping `synthetic/`)
directly out of `data/pretrain/mathwriting-2024.tgz` without unpacking 630k tiny files onto APFS!
Normalizes every expression to the EXACT same 6D format as our Notability corpus:
    [dx, dy, w=1.15, p_down, p_up, p_eos]
with `scale_y = std(y)` and arc-length resampling at `step_norm = 0.18` (matching Notability's 2pt / ~11pt).
"""
import argparse
import json
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

import numpy as np

from notability_ai.paths import DATA


def resample_stroke(pts: np.ndarray, step_norm: float = 0.18) -> np.ndarray:
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(dists)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1]
    n = max(2, int(round(total / step_norm)) + 1)
    u = np.linspace(0.0, total, n)
    xs = np.interp(u, cum, pts[:, 0])
    ys = np.interp(u, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1)


def parse_inkml_bytes(raw: bytes, step_norm: float = 0.18) -> Tuple[str, np.ndarray]:
    root = ET.fromstring(raw)
    label = ""
    strokes: List[np.ndarray] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "annotation":
            atype = elem.attrib.get("type", "")
            if atype in ("normalizedLabel", "label") and elem.text:
                if atype == "normalizedLabel" or not label:
                    label = elem.text.strip()
        elif tag == "trace" and elem.text:
            pts = []
            for tok in elem.text.strip().split(","):
                parts = tok.strip().split()
                if len(parts) >= 2:
                    pts.append((float(parts[0]), float(parts[1])))
            if len(pts) >= 2:
                strokes.append(np.array(pts, dtype=np.float32))
    if not label or not strokes:
        return "", np.zeros((0, 6), dtype=np.float32)

    all_raw = np.concatenate(strokes, axis=0)
    scale_y = float(np.std(all_raw[:, 1]))
    if scale_y < 1e-3:
        scale_y = max(1.0, float(np.ptp(all_raw[:, 0])) * 0.25)

    # Normalize coordinates first, then arc-length resample in normalized units
    norm_strokes = [resample_stroke(s / scale_y, step_norm=step_norm) for s in strokes]
    norm_strokes = [s for s in norm_strokes if len(s) >= 2]
    if not norm_strokes:
        return "", np.zeros((0, 6), dtype=np.float32)

    all_n = np.concatenate(norm_strokes, axis=0)
    prev_x = float(all_n[0, 0])
    prev_y = float(np.median(all_n[:, 1]))
    rows = []
    for si, arr in enumerate(norm_strokes):
        last_s = (si == len(norm_strokes) - 1)
        for pi in range(len(arr)):
            x, y = float(arr[pi, 0]), float(arr[pi, 1])
            dx = np.clip(x - prev_x, -8.0, 8.0)
            dy = np.clip(y - prev_y, -8.0, 8.0)
            prev_x, prev_y = x, y
            end_s = (pi == len(arr) - 1)
            if end_s and last_s:
                st = (0.0, 0.0, 1.0)
            elif end_s:
                st = (0.0, 1.0, 0.0)
            else:
                st = (1.0, 0.0, 0.0)
            rows.append([dx, dy, 1.15, st[0], st[1], st[2]])
    return label, np.array(rows, dtype=np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgz", default=str(DATA / "pretrain" / "mathwriting-2024.tgz"))
    ap.add_argument("--out-dir", default=str(DATA / "pretrain"))
    ap.add_argument("--max-samples", type=int, default=80000, help="Max human-written samples to store")
    ap.add_argument("--max-len", type=int, default=550)
    ap.add_argument("--delete-tgz", action="store_true", help="Remove .tgz after successful conversion to save 3.1GB")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "mathwriting_human.jsonl"
    npz_path = out_dir / "mathwriting_human.npz"

    seqs = {}
    kept = 0
    seen = 0
    with tarfile.open(args.tgz, "r:gz") as tf, open(man_path, "w", encoding="utf-8") as mf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".inkml"):
                continue
            # Only real human handwriting (train/ or valid/), skip synthetic/ and symbols/
            parts = m.name.split("/")
            if "train" not in parts and "valid" not in parts:
                continue
            split = "val" if "valid" in parts else "train"
            seen += 1
            f = tf.extractfile(m)
            if f is None:
                continue
            try:
                label, seq = parse_inkml_bytes(f.read())
            except (ValueError, SyntaxError, KeyError, IndexError):
                continue
            if not label or len(seq) < 20 or len(seq) > args.max_len:
                continue
            sid = f"mw_{kept:06d}"
            seqs[sid] = seq
            mf.write(json.dumps({"id": sid, "split": split, "label": label, "seq_len": int(len(seq))}, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 10000 == 0:
                print(f"  parsed {kept} human math expressions (seen {seen})...", flush=True)
            if kept >= args.max_samples:
                break

    print(f"Saving {kept} trajectories (float16) -> {npz_path}...", flush=True)
    np.savez_compressed(npz_path, **seqs)
    print(f"DONE: {kept} human MathWriting trajectories ({npz_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    if args.delete_tgz and kept >= 10000:
        Path(args.tgz).unlink(missing_ok=True)
        print("Deleted source .tgz to reclaim 3.1 GB", flush=True)


if __name__ == "__main__":
    main()
