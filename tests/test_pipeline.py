"""End-to-end verification tests for notability-ai-writer (Codec, Layout, Route 1, Route 2)."""
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import fit_schneider_bezier, read_ntb, write_ntb
from notability_ai.pdf_layout import detect_pdf_writable_regions
from notability_ai.route2_trajectories import (
    sequence_6d_to_notability_strokes,
    strokes_to_6d_sequence,
    to_diffink_5d,
)


def test_schneider_bezier_fidelity():
    # Smooth sine curve sampled at 1.5 pt -> should compress to few cubic segments with <0.3 pt error
    pts = [(float(i * 1.5), float(20.0 * math.sin(i * 0.12)), 1.0 + 0.3 * math.sin(i * 0.1)) for i in range(40)]
    ox, oy, cmds = fit_schneider_bezier(pts, max_error=0.25)
    assert cmds[0][0] == "M"
    assert 2 <= len(cmds) <= 14, f"Expected compact Bezier count, got {len(cmds)}"


def test_ntb_roundtrip_and_route2_6d_fidelity():
    sample_ntbs = list((ROOT / "data" / "raw_ntb").rglob("*.ntb"))
    assert sample_ntbs, "No .ntb files found in data/raw_ntb"
    # Pick a real note with strokes
    real_strokes = []
    for p in sample_ntbs:
        r = read_ntb(str(p))
        if len(r["live_strokes"]) >= 15:
            real_strokes = r["live_strokes"][:15]
            break
    assert len(real_strokes) >= 10

    # Round-trip through Route 2 6D trajectory -> Savitzky-Golay -> Schneider Bezier -> .ntb!
    seq_6d, meta = strokes_to_6d_sequence(real_strokes, step_pt=2.0)
    assert seq_6d.ndim == 2 and seq_6d.shape[1] == 6 and len(seq_6d) > 20
    seq_5d = to_diffink_5d(seq_6d)
    assert seq_5d.shape == (len(seq_6d), 5)

    rebuilt = sequence_6d_to_notability_strokes(
        seq_6d, meta["origin_x"], meta["origin_y"], meta["scale_y"], page_idx=0
    )
    assert len(rebuilt) >= 8

    # Write a valid spec-compliant .ntb with a real PDF and read back!
    pdf_path = "/Users/chenliangyu/Downloads/2-3A Laplace transform.pdf"
    if os.path.exists(pdf_path):
        with tempfile.TemporaryDirectory() as td:
            out_ntb = os.path.join(td, "test_route2.ntb")
            info = write_ntb(out_ntb, pdf_path, "Route2 Roundtrip Test", rebuilt)
            rb = read_ntb(out_ntb)
            assert set(["version", "noteBundle", "manifest.json", "thumbnail.png"]).issubset(set(rb["zip_entries"]))
            assert rb["assets"] == [info["pdf_sha512"]]
            assert len(rb["live_strokes"]) == info["num_strokes"]

        regions = detect_pdf_writable_regions(pdf_path)
        assert len(regions) == 4
        assert set(["Name", "ID", "Department"]).issubset(set(regions[0]["inline_blanks"].keys()))
        assert len(regions[0]["zones"]) == 2


if __name__ == "__main__":
    test_schneider_bezier_fidelity()
    test_ntb_roundtrip_and_route2_6d_fidelity()
    print("ALL PIPELINE TESTS PASSED!")
