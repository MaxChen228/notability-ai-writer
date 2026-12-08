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
from typing import Any, Dict, List, Optional, Tuple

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
        self.vtables: List[Tuple[bytes, int]] = []
        self._cur_fields: Dict[int, int] = {}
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
        self.buf[self.head:self.head + align_size] = b"\x00" * align_size

    def place_bytes(self, b: bytes, align: int = 1):
        self.prep(align, len(b))
        self.head -= len(b)
        self.buf[self.head:self.head + len(b)] = b

    def place_u8(self, v: int): self.place_bytes(struct.pack("<B", v), 1)
    def place_u16(self, v: int): self.place_bytes(struct.pack("<H", v), 2)
    def place_u32(self, v: int): self.place_bytes(struct.pack("<I", v), 4)
    def place_i32(self, v: int): self.place_bytes(struct.pack("<i", v), 4)
    def place_u64(self, v: int): self.place_bytes(struct.pack("<Q", v), 8)
    def place_f32(self, v: float): self.place_bytes(struct.pack("<f", v), 4)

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
        self.buf[self.head:self.head + len(b)] = b
        self.place_u32(len(b))
        return self.offset()

    def create_byte_vector(self, b: bytes) -> int:
        self.prep(4, len(b))
        self.head -= len(b)
        self.buf[self.head:self.head + len(b)] = b
        self.place_u32(len(b))
        return self.offset()

    def create_uoffset_vector(self, offsets: List[int]) -> int:
        self.prep(4, len(offsets) * 4)
        for off in reversed(offsets):
            self.place_uoffset(off)
        self.place_u32(len(offsets))
        return self.offset()

    def create_struct_vector(self, items: List[bytes], elem_align: int = 4) -> int:
        total = sum(len(x) for x in items)
        self.prep(max(4, elem_align), total)
        for item in reversed(items):
            self.head -= len(item)
            self.buf[self.head:self.head + len(item)] = item
        self.place_u32(len(items))
        return self.offset()

    def start_object(self):
        self._cur_fields = {}
        self._obj_start = self.offset()

    def add_field_bytes(self, slot: int, b: bytes, align: int = 1):
        self.place_bytes(b, align)
        self._cur_fields[slot] = self.offset()

    def add_field_u8(self, slot: int, v: int): self.add_field_bytes(slot, struct.pack("<B", v), 1)
    def add_field_u16(self, slot: int, v: int): self.add_field_bytes(slot, struct.pack("<H", v), 2)
    def add_field_u32(self, slot: int, v: int): self.add_field_bytes(slot, struct.pack("<I", v), 4)
    def add_field_u64(self, slot: int, v: int): self.add_field_bytes(slot, struct.pack("<Q", v), 8)
    def add_field_f32(self, slot: int, v: float): self.add_field_bytes(slot, struct.pack("<f", v), 4)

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
        return bytes(self.buf[self.head:])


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
    return (
        (mt ** 3)[:, None] * p0
        + (3 * mt ** 2 * u)[:, None] * p1
        + (3 * mt * u ** 2)[:, None] * p2
        + (u ** 3)[:, None] * p3
    )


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
    b0 = mt ** 3
    b1 = 3 * mt ** 2 * u
    b2 = 3 * mt * u ** 2
    b3 = u ** 3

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
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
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
    left = _fit_cubic_recursive(pts[:split_idx + 1], ws[:split_idx + 1], t_hat1, t_center, max_error, depth + 1)
    right = _fit_cubic_recursive(pts[split_idx:], ws[split_idx:], -t_center, t_hat2, max_error, depth + 1)
    return left + right


def fit_schneider_bezier(
    pts: List[Tuple[float, float, float]],
    max_error: float = 0.25,
    smooth_window: int = 3,
) -> Tuple[float, float, List[Tuple]]:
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

    cmds: List[Tuple] = [("M", float(xy[0, 0]), float(xy[0, 1]), float(ws[0]))]
    for p0, p1, p2, p3, w_end in cubics:
        cmds.append(("C", float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1]), w_end))
    return ox, oy, cmds


def encode_notability_path(cmds: List[Tuple], use_f32: bool = False, opacity: int = 255) -> bytes:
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
def write_ntb(
    out_ntb_path: str,
    pdf_path: str,
    title: str,
    strokes: List[Dict[str, Any]],
    owner_id: str = "1fd75e92-cacc-4eae-9179-43738aa8a1e5",
    base_ts_ms: Optional[int] = None,
    thumbnail_png_bytes: Optional[bytes] = None,
    subject_id: str = "27278416-d9e5-411c-af93-0b0dd45dc00c",
    subject_name: str = "微積分2",
    bezier_max_error: float = 0.25,
) -> Dict[str, Any]:
    pdf_bytes = open(pdf_path, "rb").read()
    sha512_raw = hashlib.sha512(pdf_bytes).digest()
    sha512_hex = sha512_raw.hex()

    doc = fitz.open(pdf_path)
    page_sizes = [(float(p.rect.width), float(p.rect.height)) for p in doc]
    num_pages = len(page_sizes)
    doc.close()

    if base_ts_ms is None:
        base_ts_ms = int(time.time() * 1000)

    b = FBBuilder(65536)

    def make_event(site: int, op: int, ts1: int, ts2: int, etype: int, payload_off: int, ts3: Optional[int] = None) -> int:
        b.start_object()
        b.add_field_bytes(0, struct.pack("<II", site, op), align=4)
        b.add_field_u64(1, ts1)
        b.add_field_u64(2, ts2)
        if ts3 is not None:
            b.add_field_u64(3, ts3)
        b.add_field_u8(4, etype)
        b.add_field_uoffset(5, payload_off)
        return b.end_object()

    event_offs = []

    # Event 0: Type 1 (Document settings)
    title_s = b.create_string(title)
    b.start_object(); b.add_field_uoffset(0, title_s); t1_f0 = b.end_object()

    b.start_object()
    b.add_field_u8(0, 2); b.add_field_f32(1, 36.0); b.add_field_u8(2, 1); b.add_field_u8(3, 0); b.add_field_u8(5, 13)
    t1_p_style = b.end_object()
    b.start_object()
    b.add_field_uoffset(0, t1_p_style)
    b.add_field_bytes(3, struct.pack("<ff", page_sizes[0][0], page_sizes[0][1]), align=4)
    b.add_field_bytes(4, struct.pack("<ff", 0.0, 0.0), align=4)
    t1_p_wrap = b.end_object()
    b.start_object(); b.add_field_uoffset(0, t1_p_wrap); t1_f1 = b.end_object()

    locale_s = b.create_string("zh_TW")
    b.start_object(); b.add_field_uoffset(0, locale_s); t1_f2 = b.end_object()
    font_s = b.create_string("Inter")
    b.start_object()
    b.add_field_uoffset(0, t1_f0); b.add_field_uoffset(1, t1_f1); b.add_field_uoffset(2, t1_f2)
    b.add_field_u8(3, 1); b.add_field_uoffset(4, font_s); b.add_field_f32(5, 14.0)
    b.add_field_u8(6, 0); b.add_field_u8(7, 0)
    event_offs.append(make_event(0, 0, base_ts_ms, base_ts_ms + 50, 1, b.end_object()))

    # Event 1: Type 3 (PDF page group, id=(0, 1))
    pdf_title_s = b.create_string(title)
    mime_s = b.create_string("application/pdf")
    b.start_object()
    b.add_field_bytes(0, sha512_raw, align=1); b.add_field_uoffset(1, pdf_title_s)
    b.add_field_uoffset(2, mime_s); b.add_field_u32(3, len(pdf_bytes))
    asset_ref = b.end_object()

    page_size_vec = b.create_struct_vector([struct.pack("<ff", w, h) for w, h in page_sizes], elem_align=4)
    b.start_object()
    b.add_field_uoffset(0, asset_ref); b.add_field_u32(2, num_pages); b.add_field_u32(3, num_pages)
    b.add_field_uoffset(5, page_size_vec)
    t3_f1_f1 = b.end_object()
    b.start_object()
    b.add_field_uoffset(1, t3_f1_f1)
    b.add_field_bytes(3, struct.pack("<ff", page_sizes[0][0], page_sizes[0][1]), align=4)
    t3_f1 = b.end_object()
    b.start_object(); b.add_field_uoffset(1, t3_f1); b.add_field_u32(2, num_pages)
    event_offs.append(make_event(0, 1, base_ts_ms + 10, base_ts_ms + 50, 3, b.end_object()))

    # Event 2: Type 1 (Paper margins, id=(0, 2))
    b.start_object(); b.add_field_u8(2, 1); b.add_field_u8(3, 0); b.add_field_u8(5, 13); t1b_s = b.end_object()
    b.start_object()
    b.add_field_uoffset(0, t1b_s)
    b.add_field_bytes(3, struct.pack("<ff", page_sizes[0][0], page_sizes[0][1]), align=4)
    b.add_field_bytes(4, struct.pack("<ff", 36.0, 36.0), align=4)
    t1b_w = b.end_object()
    b.start_object(); b.add_field_uoffset(0, t1b_w); t1b_f1 = b.end_object()
    b.start_object(); b.add_field_uoffset(1, t1b_f1); b.add_field_u8(3, 0)
    event_offs.append(make_event(0, 2, base_ts_ms + 15, base_ts_ms + 50, 1, b.end_object()))

    # Event 3: Type 2 (Asset Registration, id=(65535, 1))
    b.start_object(); b.add_field_bytes(0, sha512_raw, align=1)
    event_offs.append(make_event(65535, 1, base_ts_ms + 20, base_ts_ms + 60, 2, b.end_object()))

    # Events 4..N: Type 15 (Ink Strokes)
    cur_ts = base_ts_ms + 1000
    op_counter = 4
    for st in strokes:
        if "raw_bezier" in st:
            ox, oy, cmds = st["raw_bezier"]
            if not cmds:
                continue
            max_rel = 0.0
            for c in cmds:
                if c[0] == "M":
                    max_rel = max(max_rel, abs(c[1]), abs(c[2]))
                elif c[0] == "C":
                    max_rel = max(max_rel, abs(c[1]), abs(c[2]), abs(c[3]), abs(c[4]), abs(c[5]), abs(c[6]))
            use_f32 = max_rel > 1500.0
            length = max(4.0, len(cmds) * 3.0)
        else:
            pts = st["pts"]
            if not pts:
                continue
            ox, oy, cmds = fit_schneider_bezier(pts, max_error=bezier_max_error)
            max_rel = max(abs(x - ox) for x, _, _ in pts) + max(abs(y - oy) for _, y, _ in pts)
            use_f32 = max_rel > 1500.0
            length = sum(math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1]) for i in range(len(pts)-1))

        rgba = st.get("rgba", (0, 0, 0, 255))
        path_bytes = encode_notability_path(cmds, use_f32=use_f32, opacity=rgba[3])
        path_vec = b.create_byte_vector(path_bytes)

        dur_ms = int(st.get("dur_ms", max(60, min(900, int(length * 8.0 + 70)))))
        ts_start = cur_ts
        ts_end = ts_start + dur_ms
        cur_ts = ts_end + int(st.get("pause_ms", 95))

        b.start_object()
        b.add_field_bytes(0, struct.pack("<III", 0, 1, int(st["page"])), align=4)
        b.add_field_bytes(1, struct.pack("<ff", ox, oy), align=4)
        b.add_field_bytes(7, bytes(rgba), align=1)
        b.add_field_f32(8, float(st.get("width", 0.5977)))
        b.add_field_uoffset(9, path_vec)
        b.add_field_u32(15, dur_ms)
        event_offs.append(make_event(0, op_counter, ts_end, ts_end + 30, 15, b.end_object(), ts3=ts_start))
        op_counter += 2

    # Root table (matching official iPad 16.15.1 export)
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
    note_bundle_bytes = b.finish(b.end_object())

    if thumbnail_png_bytes is None:
        d_thumb = fitz.open(pdf_path)
        p0_pix = d_thumb[0].get_pixmap(matrix=fitz.Matrix(864.0 / d_thumb[0].rect.width, 1118.0 / d_thumb[0].rect.height))
        buf_io = io.BytesIO()
        Image.frombytes("RGB", [p0_pix.width, p0_pix.height], p0_pix.samples).save(buf_io, format="PNG")
        thumbnail_png_bytes = buf_io.getvalue()
        d_thumb.close()

    manifest_bytes = json.dumps(
        {"appVersion": "16.15.1", "subjectId": subject_id, "subjectName": subject_name},
        ensure_ascii=False, indent=2,
    ).encode("utf-8")

    with zipfile.ZipFile(out_ntb_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("version", b"1")
        zf.writestr("noteBundle", note_bundle_bytes)
        zf.writestr(f"assets/{sha512_hex}.pdf", pdf_bytes)
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("thumbnail.png", thumbnail_png_bytes)

    return {
        "ntb_path": out_ntb_path,
        "noteBundle_bytes": len(note_bundle_bytes),
        "pdf_sha512": sha512_hex,
        "num_pages": num_pages,
        "num_strokes": len(event_offs) - 4,
    }


# ============================================================================
# 4. .ntb Reader (handles Type 15, Type 24 lasso moves, Type 25 erasures, f16/f32, linear/cubic)
# ============================================================================
def read_note_bundle(fb: bytes) -> Dict[str, Any]:
    def u32(o): return struct.unpack_from("<I", fb, o)[0]
    def i32(o): return struct.unpack_from("<i", fb, o)[0]
    def u16(o): return struct.unpack_from("<H", fb, o)[0]
    def u64(o): return struct.unpack_from("<Q", fb, o)[0]
    def f32(o): return struct.unpack_from("<f", fb, o)[0]

    def get_f(t):
        vt = t - i32(t)
        vl = u16(vt)
        return {i: t + u16(vt + 4 + i * 2) for i in range((vl - 4) // 2) if u16(vt + 4 + i * 2) != 0}

    root = u32(0)
    rf = get_f(root)
    if 6 not in rf:
        return {"assets": [], "pages": [], "live_strokes": [], "total_events": 0}
    vec_pos = rf[6] + u32(rf[6])
    n = u32(vec_pos)

    strokes: Dict[Tuple[int, int], Dict[str, Any]] = {}
    deleted = set()
    assets = []
    pages_info = []

    for idx in range(n):
        ep = vec_pos + 4 + idx * 4
        t = ep + u32(ep)
        f = get_f(t)
        if 0 not in f or 4 not in f or 5 not in f:
            continue
        eid = struct.unpack_from("<II", fb, f[0])
        et = fb[f[4]]
        pt = f[5] + u32(f[5])
        pf = get_f(pt)

        if et == 2 and 0 in pf and pf[0] + 64 <= len(fb):
            assets.append(fb[pf[0]:pf[0] + 64].hex())
        elif et == 3:
            pages_info.append({"id": eid, "fields": sorted(pf.keys()), "count": u32(pf[2]) if 2 in pf else 1})
        elif et == 15 and 0 in pf and 1 in pf and 9 in pf:
            pg = struct.unpack_from("<III", fb, pf[0])
            ox, oy = struct.unpack_from("<ff", fb, pf[1])
            rgba = tuple(fb[pf[7]:pf[7] + 4]) if 7 in pf else (0, 0, 0, 255)
            width = f32(pf[8]) if 8 in pf else 0.5977
            dur = u32(pf[15]) if 15 in pf else 0
            p9 = pf[9] + u32(pf[9])
            l9 = u32(p9)
            b9 = fb[p9 + 4:p9 + 4 + l9]
            if len(b9) < 3:
                continue
            hdr = b9[0]
            ncmd = struct.unpack_from("<H", b9, 1)[0]
            pos = 3
            segs = []
            for _ in range(ncmd):
                if pos >= len(b9):
                    break
                cmd = b9[pos]; pos += 1
                if hdr == 0:
                    if cmd == 3 and pos + 10 <= len(b9):
                        x, y, w, s = struct.unpack_from("<eeee", b9, pos); op = b9[pos + 8]; pos += 10
                        segs.append(("M", float(x), float(y), float(w), op))
                    elif cmd == 0 and pos + 18 <= len(b9):
                        c1x, c1y, c2x, c2y, x, y, w, s = struct.unpack_from("<eeeeeeee", b9, pos); op = b9[pos + 16]; pos += 18
                        segs.append(("C", float(c1x), float(c1y), float(c2x), float(c2y), float(x), float(y), float(w), op))
                    elif cmd == 7 and pos + 6 <= len(b9):
                        x, y, w = struct.unpack_from("<eee", b9, pos); pos += 6
                        segs.append(("M", float(x), float(y), float(w), 255))
                    elif cmd == 6 and pos + 6 <= len(b9):
                        x, y, w = struct.unpack_from("<eee", b9, pos); pos += 6
                        segs.append(("L", float(x), float(y), float(w), 255))
                    else:
                        break
                elif hdr == 1:
                    if cmd == 3 and pos + 18 <= len(b9):
                        x, y, w, s = struct.unpack_from("<ffff", b9, pos); op = b9[pos + 16]; pos += 18
                        segs.append(("M", float(x), float(y), float(w), op))
                    elif cmd == 0 and pos + 34 <= len(b9):
                        c1x, c1y, c2x, c2y, x, y, w, s = struct.unpack_from("<ffffffff", b9, pos); op = b9[pos + 32]; pos += 34
                        segs.append(("C", float(c1x), float(c1y), float(c2x), float(c2y), float(x), float(y), float(w), op))
                    else:
                        break
            if segs:
                strokes[eid] = {
                    "eid": eid, "page": pg, "ox": ox, "oy": oy, "rgba": rgba, "width": width,
                    "dur_ms": dur, "ts_start": u64(f[3]) if 3 in f else u64(f[1]),
                    "ts_end": u64(f[1]), "segs": segs,
                }
        elif et == 25 and 0 in pf:
            vp = pf[0] + u32(pf[0])
            for i in range(u32(vp)):
                deleted.add(struct.unpack_from("<II", fb, vp + 4 + i * 8))
        elif et == 24 and 0 in pf:
            vp = pf[0] + u32(pf[0])
            for i in range(u32(vp)):
                ep_i = vp + 4 + i * 4
                fi = get_f(ep_i + u32(ep_i))
                if 0 not in fi:
                    continue
                tid = struct.unpack_from("<II", fb, fi[0])
                if tid in strokes:
                    if 1 in fi:
                        strokes[tid]["page"] = struct.unpack_from("<III", fb, fi[1])
                    if 2 in fi:
                        strokes[tid]["ox"], strokes[tid]["oy"] = struct.unpack_from("<ff", fb, fi[2])

    live_strokes = [st for eid, st in strokes.items() if eid not in deleted]
    live_strokes.sort(key=lambda s: (s["page"][0], s["page"][1], s["page"][2], s["ts_start"], s["eid"]))
    return {"assets": assets, "pages": pages_info, "live_strokes": live_strokes, "total_events": n}


def read_ntb(ntb_path: str) -> Dict[str, Any]:
    with zipfile.ZipFile(ntb_path, "r") as zf:
        names = zf.namelist()
        fb = zf.read("noteBundle")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8")) if "manifest.json" in names else {}
    res = read_note_bundle(fb)
    res["zip_entries"] = names
    res["manifest"] = manifest
    return res
