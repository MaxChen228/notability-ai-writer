#!/usr/bin/env python3
"""
export_cloud_ntb.py — Resumable, polite concurrent batch exporter using `notability` CLI.

Features:
  - Filters strictly to notes containing actual HANDWRITING (skips blank imported PDFs/textbooks!)
  - Skips our own synthetic PoC notes so training data stays 100% authentic
  - Resumable per-note directory caching + JSONL progress log
  - Optional `--auto-ingest` to immediately rebuild Route 1 & Route 2 datasets after export
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from notability_ai.paths import DATA, ROOT, notability_bin

EXCLUDE_SUBSTRINGS = ("Lossless Bezier", "Auto-Solved PoC", "Personal Handwriting", "Roundtrip Test")


def export_one(nb_bin: str, yr: int, note: dict, out_root: Path, delay: float) -> dict:
    nid = note["id"]
    title = note.get("title", "")
    folder = note.get("folder") or "Unfiled"
    note_dir = out_root / str(yr) / nid
    existing = list(note_dir.glob("*.ntb")) if note_dir.exists() else []
    if existing and existing[0].stat().st_size > 100:
        return {"id": nid, "year": yr, "folder": folder, "title": title, "status": "skipped"}

    note_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        proc = subprocess.run(
            [nb_bin, "files", "export", nid, "--to", "ntb", "--out", str(note_dir)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        ntbs = list(note_dir.glob("*.ntb"))
        if proc.returncode == 0 and ntbs:
            rec = {
                "id": nid,
                "year": yr,
                "folder": folder,
                "title": title,
                "status": "ok",
                "file": str(ntbs[0].relative_to(ROOT)),
                "bytes": ntbs[0].stat().st_size,
                "sec": round(time.time() - t0, 2),
            }
        else:
            rec = {
                "id": nid,
                "year": yr,
                "folder": folder,
                "title": title,
                "status": "error",
                "rc": proc.returncode,
                "stderr": (proc.stderr or proc.stdout)[-300:],
            }
    except Exception as e:
        rec = {"id": nid, "year": yr, "folder": folder, "title": title, "status": "exception", "err": str(e)}
    if delay > 0:
        time.sleep(delay)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since-year", type=int, default=2026, help="Export notes updated >= year (default: 2026)")
    ap.add_argument("--all-types", action="store_true", help="Include non-handwriting notes too")
    ap.add_argument("--workers", type=int, default=3, help="Polite concurrent workers (default: 3)")
    ap.add_argument("--delay", type=float, default=0.35, help="Per-worker polite delay between exports")
    ap.add_argument("--max-notes", type=int, default=0, help="Optional cap (0 = all matching)")
    ap.add_argument("--refresh-catalog", action="store_true", help="Refresh cloud_notes.json first")
    ap.add_argument("--auto-ingest", action="store_true", help="Run unified Route 1 & Route 2 ingestion after export")
    args = ap.parse_args()

    nb_bin = notability_bin()
    if nb_bin is None:
        sys.exit("notability CLI not found: install Zpankz/notability-cli (cargo) or put it on PATH")

    master_dir = DATA / "master"
    master_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = master_dir / "cloud_notes.json"
    if args.refresh_catalog or not catalog_path.exists():
        raw = subprocess.check_output([nb_bin, "notes", "list", "--limit", "0", "--format", "json"])
        catalog_path.write_bytes(raw)

    notes = json.loads(catalog_path.read_text(encoding="utf-8")).get("items", [])
    selected = []
    for n in notes:
        title = str(n.get("title", ""))
        if any(bad in title for bad in EXCLUDE_SUBSTRINGS):
            continue
        if not args.all_types:
            content = n.get("content", [])
            if not (isinstance(content, list) and "HANDWRITING" in content):
                continue
        upd = str(n.get("updated_at", ""))
        try:
            yr = int(upd[:4])
        except ValueError:
            yr = 0
        if yr >= args.since_year:
            selected.append((upd, yr, n))

    selected.sort(key=lambda x: x[0], reverse=True)
    if args.max_notes > 0:
        selected = selected[: args.max_notes]

    out_root = DATA / "cloud_ntb"
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = master_dir / "cloud_export_log.jsonl"

    print(f"Target handwritten notes (updated >= {args.since_year}): {len(selected)} (workers={args.workers})", flush=True)
    ok = skipped = failed = done = 0
    lock = threading.Lock()

    with open(log_path, "a", encoding="utf-8") as logf:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(export_one, nb_bin, yr, n, out_root, args.delay) for _, yr, n in selected]
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    done += 1
                    st = rec["status"]
                    if st == "ok":
                        ok += 1
                        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        logf.flush()
                    elif st == "skipped":
                        skipped += 1
                    else:
                        failed += 1
                        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        logf.flush()
                    if done % 15 == 0 or done == len(selected) or st not in ("ok", "skipped"):
                        print(f"[{done}/{len(selected)}] ok={ok} skip={skipped} fail={failed} | {rec['folder']}/{rec['title'][:32]} -> {st}", flush=True)

    print(f"EXPORT COMPLETE: ok={ok}, skipped={skipped}, failed={failed}", flush=True)

    if args.auto_ingest:
        from notability_ai.handwriting.ingest import ingest_ntb_directory

        print("Running unified Route 1 + Route 2 ingestion on data/cloud_ntb ...", flush=True)
        summary = ingest_ntb_directory(str(out_root), str(DATA), render_sample_line_crops=200)
        print("INGEST SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
