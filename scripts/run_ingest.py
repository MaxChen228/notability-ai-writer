#!/usr/bin/env python3
"""Batch ingest all raw .ntb files into Master Corpus + Route 1 Bank + Route 2 6D Trajectories (overwrites the derived files)."""

import argparse
import json

from notability_ai.handwriting.ingest import ingest_ntb_directory
from notability_ai.paths import DATA

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", nargs="?", default=str(DATA / "raw_ntb"))
    ap.add_argument("data_root", nargs="?", default=str(DATA))
    a = ap.parse_args()
    summary = ingest_ntb_directory(a.raw_dir, a.data_root, render_sample_line_crops=150)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
