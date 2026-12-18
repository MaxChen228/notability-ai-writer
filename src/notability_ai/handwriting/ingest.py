"""
ingest.py — Unified Batch .ntb Ingestion Pipeline (feeds BOTH Route 1 & Route 2!).

Scans a directory of raw .ntb files (e.g. synced from gdrive:Notability or nb-cli) and builds:
  1. data/master/corpus_summary.json + data/master/notes_index.jsonl
  2. data/route1_bank/glyph_candidates.jsonl (lossless raw-Bezier single glyphs + short ligatures, size-bucketed)
  3. data/route2_seq/lines_manifest.jsonl + trajectories_6d.npz (line/equation clusters with 6D & 5D tensors
     + optional crisp white-background line crops for VLM/OCR auto-labeling!)
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from notability_ai.handwriting.ntb_codec import read_ntb
from notability_ai.handwriting.renderer import render_strokes_crop, stroke_bbox
from notability_ai.handwriting.route2.trajectories import strokes_to_6d_sequence


def is_clean_pen_stroke(st: dict[str, Any]) -> bool:
    """Filter out translucent highlighters, giant page borders, and degenerate dots."""
    r, g, b, a = st["rgba"]
    # Highlighters have alpha < 200 or very thick width > 3.5 pt
    if a < 200 or st["width"] > 3.5:
        return False
    bb = stroke_bbox(st)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    if w > 350 or h > 350:
        return False
    if max(w, h) < 0.8:
        return False
    return True


def _boxes_close_for_glyph(b1, b2, dt_ms: int) -> bool:
    if dt_ms > 1800:
        return False
    w1, h1 = max(1.0, b1[2] - b1[0]), max(1.0, b1[3] - b1[1])
    w2, h2 = max(1.0, b2[2] - b2[0]), max(1.0, b2[3] - b2[1])
    if (w1 > 22 and h1 < 6) or (w2 > 22 and h2 < 6):
        return False
    dx = max(0.0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dy = max(0.0, max(b1[1] - b2[3], b2[1] - b1[3]))
    if dx == 0 and dy == 0:
        mw = max(b1[2], b2[2]) - min(b1[0], b2[0])
        mh = max(b1[3], b2[3]) - min(b1[1], b2[1])
        return mw < 30 and mh < 42
    if dx == 0 and dy < 6.5:
        x_ov = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
        if x_ov >= 0.45 * min(w1, w2):
            mw = max(b1[2], b2[2]) - min(b1[0], b2[0])
            mh = max(b1[3], b2[3]) - min(b1[1], b2[1])
            return mw < 24 and mh < 32
    return False


def segment_page_into_lines(page_strokes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """
    Spatiotemporal line / equation-block segmentation for Route 2 training:
    Groups strokes written within same vertical band & temporal window into clean lines.
    """
    if not page_strokes:
        return []
    items = [(st, stroke_bbox(st)) for st in page_strokes]
    items.sort(key=lambda x: (x[0]["ts_start"], x[0]["eid"]))

    lines: list[dict[str, Any]] = []
    for st, bb in items:
        cy = 0.5 * (bb[1] + bb[3])
        placed = False
        # Check recent active lines (last 4 lines)
        for ln in reversed(lines[-4:]):
            dt = abs(st["ts_start"] - ln["t_end"])
            # Same line if vertical band overlaps & horizontal gap isn't across the whole page & dt < 45s
            ly0, ly1 = ln["bb"][1], ln["bb"][3]
            l_cy = 0.5 * (ly0 + ly1)
            y_close = (ly0 - 16 <= cy <= ly1 + 16) or abs(cy - l_cy) <= 18
            dx = max(0.0, max(ln["bb"][0] - bb[2], bb[0] - ln["bb"][2]))
            if y_close and dx <= 55.0 and dt <= 45000:
                ln["strokes"].append(st)
                ln["bb"] = (
                    min(ln["bb"][0], bb[0]),
                    min(ln["bb"][1], bb[1]),
                    max(ln["bb"][2], bb[2]),
                    max(ln["bb"][3], bb[3]),
                )
                ln["t_end"] = max(ln["t_end"], st["ts_end"])
                placed = True
                break
        if not placed:
            lines.append({"strokes": [st], "bb": bb, "t_end": st["ts_end"]})

    # Filter to meaningful training lines (>= 5 strokes, reasonable aspect ratio & width)
    clean_lines = []
    for ln in lines:
        x0, y0, x1, y1 = ln["bb"]
        w, h = x1 - x0, y1 - y0
        if len(ln["strokes"]) >= 5 and w >= 35.0 and 6.0 <= h <= 140.0 and len(ln["strokes"]) <= 260:
            clean_lines.append(ln["strokes"])
    return clean_lines


def segment_page_into_glyphs(page_strokes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spatiotemporal single-glyph / short-ligature clustering for Route 1 lossless bank."""
    items = [(st, stroke_bbox(st)) for st in page_strokes]
    items.sort(key=lambda x: (x[0]["ts_start"], x[0]["eid"]))
    clusters = []
    for st, bb in items:
        merged = False
        for cl in reversed(clusters[-3:]):
            dt = abs(st["ts_start"] - cl["t_end"])
            if len(cl["strokes"]) < 4 and _boxes_close_for_glyph(cl["bb"], bb, dt):
                cl["strokes"].append(st)
                cl["bb"] = (
                    min(cl["bb"][0], bb[0]),
                    min(cl["bb"][1], bb[1]),
                    max(cl["bb"][2], bb[2]),
                    max(cl["bb"][3], bb[3]),
                )
                cl["t_end"] = max(cl["t_end"], st["ts_end"])
                merged = True
                break
        if not merged:
            clusters.append({"strokes": [st], "bb": bb, "t_end": st["ts_end"]})

    out = []
    for cl in clusters:
        x0, y0, x1, y1 = cl["bb"]
        w, h = x1 - x0, y1 - y0
        if max(w, h) >= 4.0 and w <= 38.0 and h <= 55.0:
            out.append(cl)
    return out


def _short_hash(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


@dataclass
class _Totals:
    raw_strokes: int = 0
    clean_strokes: int = 0
    glyph_candidates: int = 0
    training_lines: int = 0
    crops_rendered: int = 0


@dataclass
class _Sinks:
    """Output handles and accumulators shared by every note in one ingestion run."""

    out_root: Path
    glyph_f: Any
    lines_f: Any
    crops_dir: Path
    crop_budget: int
    seq: dict[str, np.ndarray] = field(default_factory=dict)
    totals: _Totals = field(default_factory=_Totals)

    def render_crop(self, lid: str, strokes: list[dict[str, Any]]) -> str | None:
        """Sample line crop for visual inspection, until the budget is spent; returns its path relative to out_root."""
        if self.totals.crops_rendered >= self.crop_budget:
            return None
        crop_file = self.crops_dir / f"{lid}.png"
        render_strokes_crop(strokes, str(crop_file), pad=8.0, scale=2.0)
        self.totals.crops_rendered += 1
        return str(crop_file.relative_to(self.out_root))


def _glyph_record(rel: str, page: int, gid: str, cl: dict[str, Any]) -> dict[str, Any]:
    x0, y0, x1, y1 = cl["bb"]
    return {
        "id": gid,
        "note": rel,
        "page": page,
        "bb": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "w": round(x1 - x0, 2),
        "h": round(y1 - y0, 2),
        "strokes": [
            {
                "ox": round(s["ox"], 3),
                "oy": round(s["oy"], 3),
                "width": round(s["width"], 4),
                "dur_ms": s["dur_ms"],
                "segs": [[c[0]] + [round(float(v), 3) for v in c[1:]] for c in s["segs"]],
            }
            for s in cl["strokes"]
        ],
    }


def _write_glyphs(sinks: _Sinks, rel: str, page: int, page_strokes: list[dict[str, Any]]) -> int:
    """Route 1: lossless raw-Bezier glyph candidates. Returns the number written."""
    clusters = segment_page_into_glyphs(page_strokes)
    for ci, cl in enumerate(clusters):
        first_eid = cl["strokes"][0].get("eid", ci)
        gid = "g_" + _short_hash(f"{rel}|{page}|{first_eid}|{len(cl['strokes'])}")
        sinks.glyph_f.write(json.dumps(_glyph_record(rel, page, gid, cl), ensure_ascii=False) + "\n")
    sinks.totals.glyph_candidates += len(clusters)
    return len(clusters)


def _write_lines(sinks: _Sinks, rel: str, page: int, page_strokes: list[dict[str, Any]]) -> int:
    """Route 2: line / equation 6D trajectories. Returns the number written."""
    written = 0
    for li, l_strokes in enumerate(segment_page_into_lines(page_strokes)):
        first_eid = l_strokes[0].get("eid", li)
        lid = "l_" + _short_hash(f"{rel}|{page}|{first_eid}|{len(l_strokes)}")
        seq_6d, meta = strokes_to_6d_sequence(l_strokes, step_pt=2.0, normalize_scale=True)
        if len(seq_6d) < 12 or len(seq_6d) > 2500:
            continue
        sinks.seq[lid] = seq_6d
        crop_rel = sinks.render_crop(lid, l_strokes)
        bbs = [stroke_bbox(s) for s in l_strokes]
        lbb = [
            round(min(b[0] for b in bbs), 2),
            round(min(b[1] for b in bbs), 2),
            round(max(b[2] for b in bbs), 2),
            round(max(b[3] for b in bbs), 2),
        ]
        sinks.lines_f.write(
            json.dumps(
                {
                    "id": lid,
                    "note": rel,
                    "page": page,
                    "num_strokes": len(l_strokes),
                    "seq_len": int(len(seq_6d)),
                    "bb": lbb,
                    "norm": {k: round(float(v), 4) for k, v in meta.items()},
                    "crop": crop_rel,
                    "label": None,  # To be populated by batch VLM/OCR auto-labeler
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        sinks.totals.training_lines += 1
        written += 1
    return written


def _ingest_note(sinks: _Sinks, rel: str, res: dict[str, Any]) -> dict[str, Any]:
    """Route both outputs from one parsed note; returns its notes_index row."""
    live = res["live_strokes"]
    clean = [s for s in live if is_clean_pen_stroke(s)]
    sinks.totals.raw_strokes += len(live)
    sinks.totals.clean_strokes += len(clean)

    by_page: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for s in clean:
        by_page.setdefault(s["page"], []).append(s)

    note_glyphs = 0
    note_lines = 0
    for pg, pg_strokes in by_page.items():
        note_glyphs += _write_glyphs(sinks, rel, pg[2], pg_strokes)
        note_lines += _write_lines(sinks, rel, pg[2], pg_strokes)

    return {
        "note": rel,
        "subject": res.get("manifest", {}).get("subjectName", ""),
        "pages_with_ink": len(by_page),
        "live_strokes": len(live),
        "clean_pen_strokes": len(clean),
        "glyph_candidates": note_glyphs,
        "training_lines": note_lines,
    }


def ingest_ntb_directory(
    raw_ntb_dir: str,
    data_root: str,
    render_sample_line_crops: int = 120,
) -> dict[str, Any]:
    raw_root = Path(raw_ntb_dir)
    out_root = Path(data_root)
    (out_root / "master").mkdir(parents=True, exist_ok=True)
    (out_root / "route1_bank").mkdir(parents=True, exist_ok=True)
    (out_root / "route2_seq").mkdir(parents=True, exist_ok=True)
    crops_dir = out_root / "route2_seq" / "line_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    ntb_files = sorted(raw_root.rglob("*.ntb"))
    if not ntb_files:  # never truncate the corpus/bank/trajectory outputs from an empty or mistyped input dir
        raise FileNotFoundError(f"no .ntb files under {raw_root}")
    notes_index: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    with (
        open(out_root / "route1_bank" / "glyph_candidates.jsonl", "w", encoding="utf-8") as glyph_f,
        open(out_root / "route2_seq" / "lines_manifest.jsonl", "w", encoding="utf-8") as lines_f,
    ):
        sinks = _Sinks(out_root, glyph_f, lines_f, crops_dir, render_sample_line_crops)
        for ntb_path in ntb_files:
            rel = str(ntb_path.relative_to(raw_root))
            try:
                res = read_ntb(str(ntb_path))
            except Exception as e:
                errors.append({"file": rel, "error": str(e)})
                continue
            notes_index.append(_ingest_note(sinks, rel, res))

    totals = sinks.totals
    np.savez_compressed(out_root / "route2_seq" / "trajectories_6d.npz", **sinks.seq)

    with open(out_root / "master" / "notes_index.jsonl", "w", encoding="utf-8") as nf:
        for row in notes_index:
            nf.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "ntb_files_found": len(ntb_files),
        "ntb_files_parsed": len(notes_index),
        "ntb_parse_errors": len(errors),
        "errors": errors[:10],
        "total_live_strokes": totals.raw_strokes,
        "total_clean_pen_strokes": totals.clean_strokes,
        "route1_glyph_candidates": totals.glyph_candidates,
        "route2_training_lines": totals.training_lines,
        "route2_sample_crops_rendered": totals.crops_rendered,
        "route2_npz_path": str(out_root / "route2_seq" / "trajectories_6d.npz"),
    }
    (out_root / "master" / "corpus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
