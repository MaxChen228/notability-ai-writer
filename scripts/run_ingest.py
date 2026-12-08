#!/usr/bin/env python3
"""Batch ingest all raw .ntb files into Master Corpus + Route 1 Bank + Route 2 6D Trajectories."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ingest import ingest_ntb_directory

if __name__ == "__main__":
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "raw_ntb")
    data_root = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data")
    summary = ingest_ntb_directory(raw_dir, data_root, render_sample_line_crops=150)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
