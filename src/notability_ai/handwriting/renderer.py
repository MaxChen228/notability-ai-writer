"""
renderer.py — Pixel-calibrated (ws=0.78, IoU=0.910+ vs official Notability PDF)
4x supersampled variable-width cubic Bezier renderer.
Supports both:
  - Full PDF page overlay rendering (for QA & thumbnail generation)
  - Clean white-background cropped ink rendering (for VLM/OCR auto-labeling)
"""

import io
import math
from typing import Any

import fitz
import numpy as np
from PIL import Image, ImageDraw

from notability_ai.handwriting.ntb_codec import read_ntb


def stroke_bbox(st: dict[str, Any]) -> tuple[float, float, float, float]:
    ox, oy = st["ox"], st["oy"]
    xs, ys = [], []
    for seg in st["segs"]:
        if seg[0] == "M":
            xs.append(ox + seg[1])
            ys.append(oy + seg[2])
        elif seg[0] == "L":
            xs.append(ox + seg[1])
            ys.append(oy + seg[2])
        elif seg[0] == "C":
            xs.extend([ox + seg[1], ox + seg[3], ox + seg[5]])
            ys.extend([oy + seg[2], oy + seg[4], oy + seg[6]])
    return (min(xs), min(ys), max(xs), max(ys)) if xs else (0.0, 0.0, 0.0, 0.0)


def _draw_stroke_on_mask(
    draw: ImageDraw.ImageDraw,
    st: dict[str, Any],
    ss: float,
    width_scale: float = 0.78,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    fill=0,
):
    ox, oy = st["ox"] - offset_x, st["oy"] - offset_y
    base_w = st["width"] * ss * width_scale
    cur = None
    cur_w = 1.0
    for seg in st["segs"]:
        cmd = seg[0]
        if cmd == "M":
            cur = ((ox + seg[1]) * ss, (oy + seg[2]) * ss)
            w = float(seg[3])
            cur_w = w if 0.1 < w < 6.0 else 1.2
            rad = max(0.3, base_w * cur_w * 0.5)
            draw.ellipse([cur[0] - rad, cur[1] - rad, cur[0] + rad, cur[1] + rad], fill=fill)
        elif cmd == "L" and cur is not None:
            p1 = ((ox + seg[1]) * ss, (oy + seg[2]) * ss)
            w1 = float(seg[3])
            w1 = w1 if 0.1 < w1 < 6.0 else 1.2
            r0 = max(0.3, base_w * cur_w * 0.5)
            r1 = max(0.3, base_w * w1 * 0.5)
            dx, dy = p1[0] - cur[0], p1[1] - cur[1]
            dist = math.hypot(dx, dy)
            if dist > 1e-4:
                nx, ny = -dy / dist, dx / dist
                draw.polygon(
                    [
                        (cur[0] + nx * r0, cur[1] + ny * r0),
                        (p1[0] + nx * r1, p1[1] + ny * r1),
                        (p1[0] - nx * r1, p1[1] - ny * r1),
                        (cur[0] - nx * r0, cur[1] - ny * r0),
                    ],
                    fill=fill,
                )
            draw.ellipse([p1[0] - r1, p1[1] - r1, p1[0] + r1, p1[1] + r1], fill=fill)
            cur = p1
            cur_w = w1
        elif cmd == "C" and cur is not None:
            p0 = cur
            p1 = ((ox + seg[1]) * ss, (oy + seg[2]) * ss)
            p2 = ((ox + seg[3]) * ss, (oy + seg[4]) * ss)
            p3 = ((ox + seg[5]) * ss, (oy + seg[6]) * ss)
            w0 = cur_w
            w1 = float(seg[7])
            w1 = w1 if 0.1 < w1 < 6.0 else 1.2
            chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1]) + math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            steps = max(6, min(40, int(chord / 1.5)))
            prev_pt = p0
            prev_rad = max(0.3, base_w * w0 * 0.5)
            for k in range(1, steps + 1):
                t = k / steps
                mt = 1.0 - t
                x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
                y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
                rad = max(0.3, base_w * (w0 * mt + w1 * t) * 0.5)
                dx, dy = x - prev_pt[0], y - prev_pt[1]
                dist = math.hypot(dx, dy)
                if dist > 1e-4:
                    nx, ny = -dy / dist, dx / dist
                    draw.polygon(
                        [
                            (prev_pt[0] + nx * prev_rad, prev_pt[1] + ny * prev_rad),
                            (x + nx * rad, y + ny * rad),
                            (x - nx * rad, y - ny * rad),
                            (prev_pt[0] - nx * prev_rad, prev_pt[1] - ny * prev_rad),
                        ],
                        fill=fill,
                    )
                draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=fill)
                prev_pt = (x, y)
                prev_rad = rad
            cur = p3
            cur_w = w1


def render_strokes_crop(
    strokes: list[dict[str, Any]],
    out_path: str | None = None,
    pad: float = 8.0,
    scale: float = 2.5,
    width_scale: float = 0.78,
) -> Image.Image:
    """Render a group of strokes onto a crisp anti-aliased white-background PNG (for VLM/OCR labeling)."""
    bbs = [stroke_bbox(s) for s in strokes]
    x0 = min(b[0] for b in bbs) - pad
    y0 = min(b[1] for b in bbs) - pad
    x1 = max(b[2] for b in bbs) + pad
    y1 = max(b[3] for b in bbs) + pad

    ss = scale * 2.0
    W = max(16, int(math.ceil((x1 - x0) * ss)))
    H = max(16, int(math.ceil((y1 - y0) * ss)))
    mask = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(mask)
    for st in strokes:
        _draw_stroke_on_mask(draw, st, ss=ss, width_scale=width_scale, offset_x=x0, offset_y=y0, fill=0)
    out = mask.resize((max(8, W // 2), max(8, H // 2)), Image.Resampling.LANCZOS).convert("RGB")
    if out_path:
        out.save(out_path)
    return out


def render_ntb_page_hq(
    ntb_path: str,
    pdf_path: str,
    page_idx: int = 0,
    out_png: str | None = None,
    width_scale: float = 0.78,
) -> Image.Image:
    res = read_ntb(ntb_path)
    doc = fitz.open(pdf_path)
    page = doc[page_idx]
    bl_2x = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
    bl_arr = np.frombuffer(bl_2x.samples, dtype=np.uint8).reshape(bl_2x.height, bl_2x.width, 3)

    ss = 4.0
    W, H = int(round(page.rect.width * ss)), int(round(page.rect.height * ss))
    mask = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(mask)
    for st in res["live_strokes"]:
        if st["page"][2] != page_idx:
            continue
        _draw_stroke_on_mask(draw, st, ss=ss, width_scale=width_scale, fill=0)

    out2x = np.array(mask.resize((bl_arr.shape[1], bl_arr.shape[0]), Image.Resampling.LANCZOS))
    alpha = (255.0 - out2x.astype(float)) / 255.0
    comp = (bl_arr.astype(float) * (1.0 - alpha[:, :, None])).astype(np.uint8)
    img = Image.fromarray(comp)
    if out_png:
        img.save(out_png)
    doc.close()
    return img


def make_thumbnail_bytes(img: Image.Image) -> bytes:
    thumb = img.resize((864, 1118), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    return buf.getvalue()
