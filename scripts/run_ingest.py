#!/usr/bin/env python3
"""Batch ingest all raw .ntb files into Master Corpus + Route 1 Bank + Route 2 6D Trajectories."""

import json
import sys

from notability_ai.ingest import ingest_ntb_directory
from notability_ai.paths import DATA

if __name__ == "__main__":
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else str(DATA / "raw_ntb")
    data_root = sys.argv[2] if len(sys.argv) > 2 else str(DATA)
    summary = ingest_ntb_directory(raw_dir, data_root, render_sample_line_crops=150)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
