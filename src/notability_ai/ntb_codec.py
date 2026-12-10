"""
ntb_codec.py — Spec-compliant Notability .ntb (FlatBuffers noteBundle) Reader & Writer.

Verified against official Notability 16.15.1 iPad .ntb exports and Notability Desktop v26.50.1:
  - ZIP container uses ZIP_STORED (method 0)
  - Entries: version ("1"), noteBundle (FlatBuffers), assets/<sha512>.pdf, manifest.json, thumbnail.png
  - Type 15 Ink strokes: 12-byte page ID, origin (ox, oy), RGBA, base width, cubic Bezier path
    (cmd 3 moveTo / cmd 0 cubicTo, f16 or f32) with per-point Apple Pencil pressure w, ms timestamps.
  - Supports BOTH:
      1) Lossless direct cubic Bezier pass-through ("raw_bezier") for Route 1 (zero resampling loss)
      2) Error-bounded Schneider cubic Bezier fitting ("pts") for Route 2 (AI-generated 6D trajectories)
"""

import hashlib
import io
import json
import math
import struct
import time
import uuid
import zipfile
from typing import Any

import fitz  # PyMuPDF
import numpy as np
from PIL import Image


# ============================================================================
# 1. Minimal FlatBuffers Builder (builds backwards, spec-compliant)
# ============================================================================
class FBBuilder:
    def __init__(self, initial_size: int = 1024):
        self.buf = bytearray(initial_size)
        self.head = initial_size
        self.vtables: list[tuple[bytes, int]] = []
        self._cur_fields: dict[int, int] = {}
        self._obj_start = 0

    def _grow(self, needed: int):
        while self.head < needed:
            old_len = len(self.buf)
            new_buf = bytearray(old_len * 2)
            new_buf[old_len:] = self.buf
            self.buf = new_buf
            self.head += old_len

    def offset(self) -> int:
        return len(self.buf) - self.head

    def prep(self, size: int, additional_bytes: int = 0):
        align_size = (~(self.offset() + additional_bytes) + 1) & (size - 1)
        self._grow(align_size + size + additional_bytes)
        self.head -= align_size
        self.buf[self.head : self.head + align_size] = b"\x00" * align_size

    def place_bytes(self, b: bytes, align: int = 1):
        self.prep(align, len(b))
        self.head -= len(b)
        self.buf[self.head : self.head + len(b)] = b

    def place_u8(self, v: int):
        self.place_bytes(struct.pack("<B", v), 1)

    def place_u16(self, v: int):
        self.place_bytes(struct.pack("<H", v), 2)

    def place_u32(self, v: int):
        self.place_bytes(struct.pack("<I", v), 4)

    def place_i32(self, v: int):
        self.place_bytes(struct.pack("<i", v), 4)

    def place_u64(self, v: int):
        self.place_bytes(struct.pack("<Q", v), 8)

    def place_f32(self, v: float):
        self.place_bytes(struct.pack("<f", v), 4)

    def place_uoffset(self, target_off: int):
        self.prep(4, 0)
        rel = self.offset() - target_off + 4
        self.place_u32(rel)

    def create_string(self, s: str) -> int:
        b = s.encode("utf-8")
        self.prep(4, len(b) + 1)
        self.head -= 1
        self.buf[self.head] = 0
        self.head -= len(b)
        self.buf[self.head : self.head + len(b)] = b
        self.place_u32(len(b))
        return self.offset()

    def create_byte_vector(self, b: bytes) -> int:
        self.prep(4, len(b))
        self.head -= len(b)
        self.buf[self.head : self.head + len(b)] = b
        self.place_u32(len(b))
        return self.offset()

    def create_uoffset_vector(self, offsets: list[int]) -> int:
        self.prep(4, len(offsets) * 4)
        for off in reversed(offsets):
            self.place_uoffset(off)
        self.place_u32(len(offsets))
        return self.offset()

    def create_struct_vector(self, items: list[bytes], elem_align: int = 4) -> int:
        total = sum(len(x) for x in items)
        self.prep(max(4, elem_align), total)
        for item in reversed(items):
            self.head -= len(item)
            self.buf[self.head : self.head + len(item)] = item
        self.place_u32(len(items))
        return self.offset()

    def start_object(self):
        self._cur_fields = {}
        self._obj_start = self.offset()

    def add_field_bytes(self, slot: int, b: bytes, align: int = 1):
        self.place_bytes(b, align)
        self._cur_fields[slot] = self.offset()

    def add_field_u8(self, slot: int, v: int):
        self.add_field_bytes(slot, struct.pack("<B", v), 1)

    def add_field_u16(self, slot: int, v: int):
        self.add_field_bytes(slot, struct.pack("<H", v), 2)

    def add_field_u32(self, slot: int, v: int):
        self.add_field_bytes(slot, struct.pack("<I", v), 4)

    def add_field_u64(self, slot: int, v: int):
        self.add_field_bytes(slot, struct.pack("<Q", v), 8)

    def add_field_f32(self, slot: int, v: float):
        self.add_field_bytes(slot, struct.pack("<f", v), 4)

    def add_field_uoffset(self, slot: int, target_off: int):
        self.place_uoffset(target_off)
        self._cur_fields[slot] = self.offset()

    def end_object(self) -> int:
        self.place_i32(0)
        table_off = self.offset()
        max_slot = max(self._cur_fields.keys()) if self._cur_fields else -1
        vlen = 4 + (max_slot + 1) * 2
        tlen = table_off - self._obj_start
        vt = bytearray()
        vt.extend(struct.pack("<HH", vlen, tlen))
        for s in range(max_slot + 1):
            vt.extend(struct.pack("<H", (table_off - self._cur_fields[s]) if s in self._cur_fields else 0))
        vt_bytes = bytes(vt)
        vt_off = None
        for existing_bytes, existing_off in self.vtables:
            if existing_bytes == vt_bytes:
                vt_off = existing_off
                break
        if vt_off is None:
            self.place_bytes(vt_bytes, align=2)
            vt_off = self.offset()
            self.vtables.append((vt_bytes, vt_off))
        table_pos = len(self.buf) - table_off
        struct.pack_into("<i", self.buf, table_pos, vt_off - table_off)
        return table_off

    def finish(self, root_off: int) -> bytes:
        self.prep(4, 4)
        self.place_uoffset(root_off)
        return bytes(self.buf[self.head :])


# ============================================================================
# 2. Philip J. Schneider Error-Bounded Cubic Bezier Fitter (for Route 2 AI strokes!)
#    Produces minimal, silky-smooth cubic segments matching Apple Pencil density.
# ============================================================================
def _chord_length_params(pts: np.ndarray) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    u = np.concatenate([[0.0], np.cumsum(dists)])
    if u[-1] > 1e-8:
        u /= u[-1]
    return u


def _eval_cubic_vec(p0, p1, p2, p3, u: np.ndarray) -> np.ndarray:
    mt = 1.0 - u
    return (mt**3)[:, None] * p0 + (3 * mt**2 * u)[:, None] * p1 + (3 * mt * u**2)[:, None] * p2 + (u**3)[:, None] * p3


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else np.array([1.0, 0.0])


def _fit_single_cubic(pts: np.ndarray, t_hat1: np.ndarray, t_hat2: np.ndarray, u: np.ndarray):
    p0, p3 = pts[0], pts[-1]
    n = len(pts)
    if n == 2:
        dist = np.linalg.norm(p3 - p0) / 3.0
        return p0, p0 + t_hat1 * dist, p3 + t_hat2 * dist, p3

    mt = 1.0 - u
    b0 = mt**3
    b1 = 3 * mt**2 * u
    b2 = 3 * mt * u**2
    b3 = u**3

    a1 = b1[:, None] * t_hat1[None, :]
    a2 = b2[:, None] * t_hat2[None, :]

    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))
    tmp = pts - (b0[:, None] * p0 + b1[:, None] * p0 + b2[:, None] * p3 + b3[:, None] * p3)
    x0 = float(np.sum(a1 * tmp))
    x1 = float(np.sum(a2 * tmp))

    det = c00 * c11 - c01 * c01
    if abs(det) < 1e-9:
        alpha_l = alpha_r = np.linalg.norm(p3 - p0) / 3.0
    else:
        alpha_l = (c11 * x0 - c01 * x1) / det
        alpha_r = (c00 * x1 - c01 * x0) / det

    seg_len = float(np.linalg.norm(p3 - p0))
    eps = 1e-6 * seg_len
    if alpha_l < eps or alpha_r < eps or alpha_l > seg_len * 1.5 or alpha_r > seg_len * 1.5:
        alpha_l = alpha_r = seg_len / 3.0

    return p0, p0 + t_hat1 * alpha_l, p3 + t_hat2 * alpha_r, p3


def _fit_cubic_recursive(
    pts: np.ndarray,
    ws: np.ndarray,
    t_hat1: np.ndarray,
    t_hat2: np.ndarray,
    max_error: float,
    depth: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    if len(pts) <= 2 or depth >= 10:
        dist = float(np.linalg.norm(pts[-1] - pts[0])) / 3.0
        return [(pts[0], pts[0] + t_hat1 * dist, pts[-1] + t_hat2 * dist, pts[-1], float(ws[-1]))]

    u = _chord_length_params(pts)
    p0, p1, p2, p3 = _fit_single_cubic(pts, t_hat1, t_hat2, u)
    fitted = _eval_cubic_vec(p0, p1, p2, p3, u)
    errs = np.sum((pts - fitted) ** 2, axis=1)
    split_idx = int(np.argmax(errs))
    max_sq = float(errs[split_idx])

    if max_sq <= max_error * max_error:
        return [(p0, p1, p2, p3, float(ws[-1]))]

    # Split at worst point
    split_idx = max(1, min(len(pts) - 2, split_idx))
    v1 = pts[split_idx - 1] - pts[split_idx]
    v2 = pts[split_idx] - pts[split_idx + 1]
    t_center = _normalize(v1 + v2)
    left = _fit_cubic_recursive(pts[: split_idx + 1], ws[: split_idx + 1], t_hat1, t_center, max_error, depth + 1)
    right = _fit_cubic_recursive(pts[split_idx:], ws[split_idx:], -t_center, t_hat2, max_error, depth + 1)
    return left + right


def fit_schneider_bezier(
    pts: list[tuple[float, float, float]],
    max_error: float = 0.25,
    smooth_window: int = 3,
) -> tuple[float, float, list[tuple]]:
    """
    Smooth polyline [(x, y, width_mult), ...] and fit minimal cubic Bezier segments
    within `max_error` pt tolerance (Schneider's algorithm).
    Returns (ox, oy, cmds) ready for Notability Type 15 f9 encoding.
    """
    if not pts:
        return 0.0, 0.0, []
    # Deduplicate consecutive identical points
    dedup = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 0.05:
            dedup.append(p)
    ox, oy = float(dedup[0][0]), float(dedup[0][1])
    if len(dedup) == 1:
        w = float(dedup[0][2])
        return ox, oy, [("M", 0.0, 0.0, w), ("C", 0.03, 0.0, 0.07, 0.0, 0.1, 0.0, w)]

    xy = np.array([[p[0] - ox, p[1] - oy] for p in dedup], dtype=np.float64)
    ws = np.array([float(p[2]) for p in dedup], dtype=np.float64)

    # Gentle endpoint-preserving moving average smoothing to remove high-freq AI sampling jitter
    if smooth_window >= 3 and len(xy) >= 5:
        k = smooth_window // 2
        xy_sm = xy.copy()
        for i in range(1, len(xy) - 1):
            lo, hi = max(0, i - k), min(len(xy), i + k + 1)
            xy_sm[i] = xy[lo:hi].mean(axis=0)
        xy = xy_sm

    t_hat1 = _normalize(xy[1] - xy[0])
    t_hat2 = _normalize(xy[-2] - xy[-1])
    cubics = _fit_cubic_recursive(xy, ws, t_hat1, t_hat2, max_error=max_error)

    cmds: list[tuple] = [("M", float(xy[0, 0]), float(xy[0, 1]), float(ws[0]))]
    for _p0, p1, p2, p3, w_end in cubics:
        cmds.append(("C", float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1]), w_end))
    return ox, oy, cmds


def encode_notability_path(cmds: list[tuple], use_f32: bool = False, opacity: int = 255) -> bytes:
    out = bytearray()
    out.append(1 if use_f32 else 0)
    out.extend(struct.pack("<H", len(cmds)))
    fmt = "<ffff" if use_f32 else "<eeee"
    fmt_c = "<ffffffff" if use_f32 else "<eeeeeeee"
    for cmd in cmds:
        if cmd[0] == "M":
            _, x, y, w = cmd
            out.append(3)
            out.extend(struct.pack(fmt, x, y, w, 1.0))
            out.append(opacity)
            out.append(0)
        elif cmd[0] == "C":
            _, c1x, c1y, c2x, c2y, x, y, w = cmd
            out.append(0)
            out.extend(struct.pack(fmt_c, c1x, c1y, c2x, c2y, x, y, w, 1.0))
            out.append(opacity)
            out.append(0)
    return bytes(out)


# ============================================================================
# 3. .ntb Writer (spec-compliant for BOTH Mac Desktop & iPad Notability!)
# ============================================================================
_APP_VERSION = "16.15.1"
_OWNER_ID_DEFAULT = "1fd75e92-cacc-4eae-9179-43738aa8a1e5"
_SUBJECT_ID_DEFAULT = "27278416-d9e5-411c-af93-0b0dd45dc00c"
_SUBJECT_NAME_DEFAULT = "微積分2"


def _make_event(
    b: FBBuilder,
    site: int,
    op: int,
    ts1: int,
    ts2: int,
    etype: int,
    payload_off: int,
    ts3: int | None = None,
) -> int:
    b.start_object()
    b.add_field_bytes(0, struct.pack("<II", site, op), align=4)
    b.add_field_u64(1, ts1)
    b.add_field_u64(2, ts2)
    if ts3 is not None:
        b.add_field_u64(3, ts3)
    b.add_field_u8(4, etype)
    b.add_field_uoffset(5, payload_off)
    return b.end_object()


def _doc_settings_payload(b: FBBuilder, title: str, page_w: float, page_h: float) -> int:
    """Type 1 payload for event 0: title, page style, locale and default font."""
    title_s = b.create_string(title)
    b.start_object()
    b.add_field_uoffset(0, title_s)
    t1_f0 = b.end_object()

    b.start_object()
    b.add_field_u8(0, 2)
    b.add_field_f32(1, 36.0)
    b.add_field_u8(2, 1)
    b.add_field_u8(3, 0)
    b.add_field_u8(5, 13)
    t1_p_style = b.end_object()
    b.start_object()
    b.add_field_uoffset(0, t1_p_style)
    b.add_field_bytes(3, struct.pack("<ff", page_w, page_h), align=4)
    b.add_field_bytes(4, struct.pack("<ff", 0.0, 0.0), align=4)
    t1_p_wrap = b.end_object()
    b.start_object()
    b.add_field_uoffset(0, t1_p_wrap)
    t1_f1 = b.end_object()

    locale_s = b.create_string("zh_TW")
    b.start_object()
    b.add_field_uoffset(0, locale_s)
    t1_f2 = b.end_object()
    font_s = b.create_string("Inter")
    b.start_object()
    b.add_field_uoffset(0, t1_f0)
    b.add_field_uoffset(1, t1_f1)
    b.add_field_uoffset(2, t1_f2)
    b.add_field_u8(3, 1)
    b.add_field_uoffset(4, font_s)
    b.add_field_f32(5, 14.0)
    b.add_field_u8(6, 0)
    b.add_field_u8(7, 0)
    return b.end_object()


def _pdf_group_payload(
    b: FBBuilder,
    title: str,
    sha512_raw: bytes,
    pdf_len: int,
    page_sizes: list[tuple[float, float]],
) -> int:
    """Type 3 payload for event 1: the embedded PDF asset and its per-page sizes."""
    num_pages = len(page_sizes)
    pdf_title_s = b.create_string(title)
    mime_s = b.create_string("application/pdf")
    b.start_object()
    b.add_field_bytes(0, sha512_raw, align=1)
    b.add_field_uoffset(1, pdf_title_s)
    b.add_field_uoffset(2, mime_s)
    b.add_field_u32(3, pdf_len)
    asset_ref = b.end_object()

    page_size_vec = b.create_struct_vector([struct.pack("<ff", w, h) for w, h in page_sizes], elem_align=4)
    b.start_object()
    b.add_field_uoffset(0, asset_ref)
    b.add_field_u32(2, num_pages)
    b.add_field_u32(3, num_pages)
    b.add_field_uoffset(5, page_size_vec)
    t3_f1_f1 = b.end_object()
    b.start_object()
    b.add_field_uoffset(1, t3_f1_f1)
    b.add_field_bytes(3, struct.pack("<ff", page_sizes[0][0], page_sizes[0][1]), align=4)
    t3_f1 = b.end_object()
    b.start_object()
    b.add_field_uoffset(1, t3_f1)
    b.add_field_u32(2, num_pages)
    return b.end_object()


def _margins_payload(b: FBBuilder, page_w: float, page_h: float) -> int:
    """Type 1 payload for event 2: paper margins (36 pt)."""
    b.start_object()
    b.add_field_u8(2, 1)
    b.add_field_u8(3, 0)
    b.add_field_u8(5, 13)
    t1b_s = b.end_object()
    b.start_object()
    b.add_field_uoffset(0, t1b_s)
    b.add_field_bytes(3, struct.pack("<ff", page_w, page_h), align=4)
    b.add_field_bytes(4, struct.pack("<ff", 36.0, 36.0), align=4)
    t1b_w = b.end_object()
    b.start_object()
    b.add_field_uoffset(0, t1b_w)
    t1b_f1 = b.end_object()
    b.start_object()
    b.add_field_uoffset(1, t1b_f1)
    b.add_field_u8(3, 0)
    return b.end_object()


def _document_events(
    b: FBBuilder,
    title: str,
    sha512_raw: bytes,
    pdf_len: int,
    page_sizes: list[tuple[float, float]],
    base_ts_ms: int,
) -> list[int]:
    """Events 0-3: document settings, PDF page group, paper margins, asset registration."""
    page_w, page_h = page_sizes[0]
    offs = [
        _make_event(b, 0, 0, base_ts_ms, base_ts_ms + 50, 1, _doc_settings_payload(b, title, page_w, page_h)),
        _make_event(b, 0, 1, base_ts_ms + 10, base_ts_ms + 50, 3, _pdf_group_payload(b, title, sha512_raw, pdf_len, page_sizes)),
        _make_event(b, 0, 2, base_ts_ms + 15, base_ts_ms + 50, 1, _margins_payload(b, page_w, page_h)),
    ]
    b.start_object()
    b.add_field_bytes(0, sha512_raw, align=1)
    offs.append(_make_event(b, 65535, 1, base_ts_ms + 20, base_ts_ms + 60, 2, b.end_object()))
    return offs


def _cmds_max_rel(cmds: list[tuple]) -> float:
    """Largest absolute coordinate in raw Bezier commands; decides f16 vs f32 encoding."""
    max_rel = 0.0
    for c in cmds:
        if c[0] == "M":
            max_rel = max(max_rel, abs(c[1]), abs(c[2]))
        elif c[0] == "C":
            max_rel = max(max_rel, abs(c[1]), abs(c[2]), abs(c[3]), abs(c[4]), abs(c[5]), abs(c[6]))
    return max_rel


def _stroke_path(st: dict[str, Any], bezier_max_error: float) -> tuple[float, float, list[tuple], bool, float] | None:
    """(ox, oy, cmds, use_f32, length) for one input stroke; None when it carries no path."""
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        if not cmds:
            return None
        return ox, oy, cmds, _cmds_max_rel(cmds) > 1500.0, max(4.0, len(cmds) * 3.0)
    pts = st["pts"]
    if not pts:
        return None
    ox, oy, cmds = fit_schneider_bezier(pts, max_error=bezier_max_error)
    max_rel = max(abs(x - ox) for x, _, _ in pts) + max(abs(y - oy) for _, y, _ in pts)
    length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    return ox, oy, cmds, max_rel > 1500.0, length


def _stroke_payload(
    b: FBBuilder,
    st: dict[str, Any],
    ox: float,
    oy: float,
    rgba: tuple[int, ...],
    dur_ms: int,
    path_vec: int,
) -> int:
    """Type 15 (ink stroke) payload."""
    b.start_object()
    b.add_field_bytes(0, struct.pack("<III", 0, 1, int(st["page"])), align=4)
    b.add_field_bytes(1, struct.pack("<ff", ox, oy), align=4)
    b.add_field_bytes(7, bytes(rgba), align=1)
    b.add_field_f32(8, float(st.get("width", 0.5977)))
    b.add_field_uoffset(9, path_vec)
    b.add_field_u32(15, dur_ms)
    return b.end_object()


def _stroke_events(b: FBBuilder, strokes: list[dict[str, Any]], base_ts_ms: int, bezier_max_error: float) -> list[int]:
    """Type 15 events for every drawable stroke, timestamped back-to-back with per-stroke pauses."""
    offs: list[int] = []
    cur_ts = base_ts_ms + 1000
    op_counter = 4
    for st in strokes:
        path = _stroke_path(st, bezier_max_error)
        if path is None:
            continue
        ox, oy, cmds, use_f32, length = path
        rgba = st.get("rgba", (0, 0, 0, 255))
        path_vec = b.create_byte_vector(encode_notability_path(cmds, use_f32=use_f32, opacity=rgba[3]))

        dur_ms = int(st.get("dur_ms", max(60, min(900, int(length * 8.0 + 70)))))
        ts_start = cur_ts
        ts_end = ts_start + dur_ms
        cur_ts = ts_end + int(st.get("pause_ms", 95))

        payload = _stroke_payload(b, st, ox, oy, rgba, dur_ms, path_vec)
        offs.append(_make_event(b, 0, op_counter, ts_end, ts_end + 30, 15, payload, ts3=ts_start))
        op_counter += 2
    return offs


def _note_bundle_bytes(b: FBBuilder, owner_id: str, base_ts_ms: int, event_offs: list[int]) -> bytes:
    """Root noteBundle table (matches the official iPad 16.15.1 export layout)."""
    ev_vec = b.create_uoffset_vector(event_offs)
    owner_s1 = b.create_string(owner_id)
    owner_s2 = b.create_string(owner_id)
    b.start_object()
    b.add_field_bytes(0, uuid.uuid4().bytes[::-1], align=1)
    b.add_field_uoffset(3, owner_s1)
    b.add_field_u64(4, base_ts_ms)
    b.add_field_uoffset(5, owner_s2)
    b.add_field_uoffset(6, ev_vec)
    b.add_field_u16(7, 24)
    return b.finish(b.end_object())


def _render_thumbnail_png(pdf_path: str) -> bytes:
    """First page of the PDF as an 864x1118 PNG."""
    doc = fitz.open(pdf_path)
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(864.0 / doc[0].rect.width, 1118.0 / doc[0].rect.height))
    buf = io.BytesIO()
    Image.frombytes("RGB", [pix.width, pix.height], pix.samples).save(buf, format="PNG")
    doc.close()
    return buf.getvalue()


def _pdf_page_sizes(pdf_path: str) -> list[tuple[float, float]]:
    doc = fitz.open(pdf_path)
    page_sizes = [(float(p.rect.width), float(p.rect.height)) for p in doc]
    doc.close()
    return page_sizes


def _manifest_bytes(subject_id: str, subject_name: str) -> bytes:
    return json.dumps(
        {"appVersion": _APP_VERSION, "subjectId": subject_id, "subjectName": subject_name},
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")


def _write_zip(
    out_ntb_path: str,
    note_bundle: bytes,
    pdf_bytes: bytes,
    sha512_hex: str,
    manifest: bytes,
    thumbnail_png: bytes,
) -> None:
    """ZIP_STORED container with the five entries Notability expects."""
    with zipfile.ZipFile(out_ntb_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("version", b"1")
        zf.writestr("noteBundle", note_bundle)
        zf.writestr(f"assets/{sha512_hex}", pdf_bytes)
        zf.writestr("manifest.json", manifest)
        zf.writestr("thumbnail.png", thumbnail_png)


def write_ntb(
    out_ntb_path: str,
    pdf_path: str,
    title: str,
    strokes: list[dict[str, Any]],
    owner_id: str = _OWNER_ID_DEFAULT,
    base_ts_ms: int | None = None,
    thumbnail_png_bytes: bytes | None = None,
    subject_id: str = _SUBJECT_ID_DEFAULT,
    subject_name: str = _SUBJECT_NAME_DEFAULT,
    bezier_max_error: float = 0.25,
) -> dict[str, Any]:
    pdf_bytes = open(pdf_path, "rb").read()
    sha512_raw = hashlib.sha512(pdf_bytes).digest()
    sha512_hex = sha512_raw.hex()
    page_sizes = _pdf_page_sizes(pdf_path)
    if base_ts_ms is None:
        base_ts_ms = int(time.time() * 1000)

    b = FBBuilder(65536)
    event_offs = _document_events(b, title, sha512_raw, len(pdf_bytes), page_sizes, base_ts_ms)
    event_offs += _stroke_events(b, strokes, base_ts_ms, bezier_max_error)
    note_bundle_bytes = _note_bundle_bytes(b, owner_id, base_ts_ms, event_offs)

    if thumbnail_png_bytes is None:
        thumbnail_png_bytes = _render_thumbnail_png(pdf_path)
    _write_zip(
        out_ntb_path,
        note_bundle_bytes,
        pdf_bytes,
        sha512_hex,
        _manifest_bytes(subject_id, subject_name),
        thumbnail_png_bytes,
    )
    return {
        "ntb_path": out_ntb_path,
        "noteBundle_bytes": len(note_bundle_bytes),
        "pdf_sha512": sha512_hex,
        "num_pages": len(page_sizes),
        "num_strokes": len(event_offs) - 4,
    }


# ============================================================================
# 4. .ntb Reader (handles Type 15, Type 24 lasso moves, Type 25 erasures, f16/f32, linear/cubic)
# ============================================================================
class _FlatReader:
    """Random access into a FlatBuffers byte string: scalars, and vtable-resolved table fields."""

    def __init__(self, fb: bytes):
        self.fb = fb

    def unpack(self, fmt: str, off: int) -> tuple[Any, ...]:
        return struct.unpack_from(fmt, self.fb, off)

    def u16(self, off: int) -> int:
        return self.unpack("<H", off)[0]

    def u32(self, off: int) -> int:
        return self.unpack("<I", off)[0]

    def i32(self, off: int) -> int:
        return self.unpack("<i", off)[0]

    def u64(self, off: int) -> int:
        return self.unpack("<Q", off)[0]

    def f32(self, off: int) -> float:
        return self.unpack("<f", off)[0]

    def fields(self, table: int) -> dict[int, int]:
        """slot -> absolute position of each present field of the table at `table`."""
        vt = table - self.i32(table)
        vl = self.u16(vt)
        return {i: table + self.u16(vt + 4 + i * 2) for i in range((vl - 4) // 2) if self.u16(vt + 4 + i * 2) != 0}


def _segments_v0(b9: bytes, ncmd: int) -> list[tuple]:
    """Header-0 path: f16 coordinates, 10/18-byte cubic/move records plus 6-byte linear/move records."""
    segs: list[tuple] = []
    pos = 3
    for _ in range(ncmd):
        if pos >= len(b9):
            break
        cmd = b9[pos]
        pos += 1
        if cmd == 3 and pos + 10 <= len(b9):
            x, y, w, s = struct.unpack_from("<eeee", b9, pos)
            op = b9[pos + 8]
            pos += 10
            segs.append(("M", float(x), float(y), float(w), op))
        elif cmd == 0 and pos + 18 <= len(b9):
            c1x, c1y, c2x, c2y, x, y, w, s = struct.unpack_from("<eeeeeeee", b9, pos)
            op = b9[pos + 16]
            pos += 18
            segs.append(("C", float(c1x), float(c1y), float(c2x), float(c2y), float(x), float(y), float(w), op))
        elif cmd == 7 and pos + 6 <= len(b9):
            x, y, w = struct.unpack_from("<eee", b9, pos)
            pos += 6
            segs.append(("M", float(x), float(y), float(w), 255))
        elif cmd == 6 and pos + 6 <= len(b9):
            x, y, w = struct.unpack_from("<eee", b9, pos)
            pos += 6
            segs.append(("L", float(x), float(y), float(w), 255))
        else:
            break
    return segs


def _segments_v1(b9: bytes, ncmd: int) -> list[tuple]:
    """Header-1 path: f32 coordinates, 18/34-byte move/cubic records."""
    segs: list[tuple] = []
    pos = 3
    for _ in range(ncmd):
        if pos >= len(b9):
            break
        cmd = b9[pos]
        pos += 1
        if cmd == 3 and pos + 18 <= len(b9):
            x, y, w, s = struct.unpack_from("<ffff", b9, pos)
            op = b9[pos + 16]
            pos += 18
            segs.append(("M", float(x), float(y), float(w), op))
        elif cmd == 0 and pos + 34 <= len(b9):
            c1x, c1y, c2x, c2y, x, y, w, s = struct.unpack_from("<ffffffff", b9, pos)
            op = b9[pos + 32]
            pos += 34
            segs.append(("C", float(c1x), float(c1y), float(c2x), float(c2y), float(x), float(y), float(w), op))
        else:
            break
    return segs


_SEGMENT_PARSERS = {0: _segments_v0, 1: _segments_v1}


def _read_stroke(r: _FlatReader, eid: tuple[int, int], f: dict[int, int], pf: dict[int, int]) -> dict[str, Any] | None:
    """Type 15 ink stroke; None when required fields are missing or the path has no segments."""
    if not (0 in pf and 1 in pf and 9 in pf):
        return None
    fb = r.fb
    pg = r.unpack("<III", pf[0])
    ox, oy = r.unpack("<ff", pf[1])
    rgba = tuple(fb[pf[7] : pf[7] + 4]) if 7 in pf else (0, 0, 0, 255)
    width = r.f32(pf[8]) if 8 in pf else 0.5977
    dur = r.u32(pf[15]) if 15 in pf else 0
    p9 = pf[9] + r.u32(pf[9])
    l9 = r.u32(p9)
    b9 = fb[p9 + 4 : p9 + 4 + l9]
    if len(b9) < 3:
        return None
    parser = _SEGMENT_PARSERS.get(b9[0])
    segs = parser(b9, struct.unpack_from("<H", b9, 1)[0]) if parser else []
    if not segs:
        return None
    return {
        "eid": eid,
        "page": pg,
        "ox": ox,
        "oy": oy,
        "rgba": rgba,
        "width": width,
        "dur_ms": dur,
        "ts_start": r.u64(f[3]) if 3 in f else r.u64(f[1]),
        "ts_end": r.u64(f[1]),
        "segs": segs,
    }


def _apply_lasso_moves(r: _FlatReader, pf: dict[int, int], strokes: dict[tuple[int, int], dict[str, Any]]) -> None:
    """Type 24: re-positions (page, origin) of already-read strokes."""
    vp = pf[0] + r.u32(pf[0])
    for i in range(r.u32(vp)):
        ep_i = vp + 4 + i * 4
        fi = r.fields(ep_i + r.u32(ep_i))
        if 0 not in fi:
            continue
        tid = r.unpack("<II", fi[0])
        if tid in strokes:
            if 1 in fi:
                strokes[tid]["page"] = r.unpack("<III", fi[1])
            if 2 in fi:
                strokes[tid]["ox"], strokes[tid]["oy"] = r.unpack("<ff", fi[2])


def read_note_bundle(fb: bytes) -> dict[str, Any]:
    r = _FlatReader(fb)
    rf = r.fields(r.u32(0))
    if 6 not in rf:
        return {"assets": [], "pages": [], "live_strokes": [], "total_events": 0}
    vec_pos = rf[6] + r.u32(rf[6])
    n = r.u32(vec_pos)

    strokes: dict[tuple[int, int], dict[str, Any]] = {}
    deleted = set()
    assets = []
    pages_info = []

    for idx in range(n):
        ep = vec_pos + 4 + idx * 4
        f = r.fields(ep + r.u32(ep))
        if 0 not in f or 4 not in f or 5 not in f:
            continue
        eid = r.unpack("<II", f[0])
        et = fb[f[4]]
        pt = f[5] + r.u32(f[5])
        pf = r.fields(pt)

        if et == 2:
            if 0 in pf and pf[0] + 64 <= len(fb):
                assets.append(fb[pf[0] : pf[0] + 64].hex())
        elif et == 3:
            pages_info.append({"id": eid, "fields": sorted(pf.keys()), "count": r.u32(pf[2]) if 2 in pf else 1})
        elif et == 15:
            st = _read_stroke(r, eid, f, pf)
            if st is not None:
                strokes[eid] = st
        elif et == 25 and 0 in pf:
            vp = pf[0] + r.u32(pf[0])
            for i in range(r.u32(vp)):
                deleted.add(r.unpack("<II", vp + 4 + i * 8))
        elif et == 24 and 0 in pf:
            _apply_lasso_moves(r, pf, strokes)

    live_strokes = [st for eid, st in strokes.items() if eid not in deleted]
    live_strokes.sort(key=lambda s: (s["page"][0], s["page"][1], s["page"][2], s["ts_start"], s["eid"]))
    return {"assets": assets, "pages": pages_info, "live_strokes": live_strokes, "total_events": n}


def read_ntb(ntb_path: str) -> dict[str, Any]:
    with zipfile.ZipFile(ntb_path, "r") as zf:
        names = zf.namelist()
        fb = zf.read("noteBundle")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8")) if "manifest.json" in names else {}
    res = read_note_bundle(fb)
    res["zip_entries"] = names
    res["manifest"] = manifest
    return res
