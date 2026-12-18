"""End-to-end verification tests for notability-ai-writer (Codec, Layout, Route 1, Route 2)."""

import math

import pytest

from notability_ai.handwriting.ntb_codec import fit_schneider_bezier, read_ntb, write_ntb
from notability_ai.handwriting.pdf_layout import detect_pdf_writable_regions
from notability_ai.handwriting.route2.trajectories import (
    sequence_6d_to_notability_strokes,
    strokes_to_6d_sequence,
    to_diffink_5d,
)
from notability_ai.paths import DATA, FIXTURES

RAW_NTB = DATA / "raw_ntb"
LAPLACE_PDF = FIXTURES / "laplace_worksheet.pdf"


def test_schneider_bezier_fidelity():
    # Smooth sine curve sampled at 1.5 pt -> should compress to few cubic segments with <0.3 pt error
    pts = [(float(i * 1.5), float(20.0 * math.sin(i * 0.12)), 1.0 + 0.3 * math.sin(i * 0.1)) for i in range(40)]
    ox, oy, cmds = fit_schneider_bezier(pts, max_error=0.25)
    assert cmds[0][0] == "M"
    assert 2 <= len(cmds) <= 14, f"Expected compact Bezier count, got {len(cmds)}"


def _real_strokes():
    ntbs = sorted(RAW_NTB.rglob("*.ntb")) if RAW_NTB.is_dir() else []
    if not ntbs:
        pytest.skip(f"no .ntb corpus under {RAW_NTB}")
    for p in ntbs:
        strokes = read_ntb(str(p))["live_strokes"]
        if len(strokes) >= 15:
            return strokes[:15]
    raise AssertionError("no .ntb under data/raw_ntb has >= 15 strokes")


def _route2_rebuilt():
    # Route 2 round trip: 6D trajectory -> 5D (DiffInk) -> back to Notability strokes.
    real_strokes = _real_strokes()
    seq_6d, meta = strokes_to_6d_sequence(real_strokes, step_pt=2.0)
    assert seq_6d.ndim == 2 and seq_6d.shape[1] == 6 and len(seq_6d) > 20
    assert to_diffink_5d(seq_6d).shape == (len(seq_6d), 5)
    return sequence_6d_to_notability_strokes(seq_6d, meta["origin_x"], meta["origin_y"], meta["scale_y"], page_idx=0)


def test_route2_6d_fidelity():
    assert len(_route2_rebuilt()) >= 8


def test_ntb_write_read_and_worksheet_regions(tmp_path):
    if not LAPLACE_PDF.exists():
        pytest.skip(f"fixture missing (gitignored): {LAPLACE_PDF}")
    rebuilt = _route2_rebuilt()
    out_ntb = tmp_path / "test_route2.ntb"
    info = write_ntb(str(out_ntb), str(LAPLACE_PDF), "Route2 Roundtrip Test", rebuilt)
    rb = read_ntb(str(out_ntb))
    assert set(["version", "noteBundle", "manifest.json", "thumbnail.png"]).issubset(set(rb["zip_entries"]))
    assert rb["assets"] == [info["pdf_sha512"]]
    assert len(rb["live_strokes"]) == info["num_strokes"]

    regions = detect_pdf_writable_regions(str(LAPLACE_PDF))
    assert len(regions) == 4
    assert set(["Name", "ID", "Department"]).issubset(set(regions[0]["inline_blanks"].keys()))
    assert len(regions[0]["zones"]) == 2
