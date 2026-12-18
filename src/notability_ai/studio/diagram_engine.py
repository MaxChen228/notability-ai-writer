"""Hand-drawn circuit diagrams: components, pin-to-pin wires and freehand paths in the user's own pen style.

Course mapping (applied where each idea actually earns its place):
- W11/W13: the model only *chooses* components and connections; this program does all geometry. Pin coordinates,
  rotations and wire elbows are computed here, never by the model doing coordinate arithmetic in its head.
- W13 tool design: unknown kinds/pins raise errors that list what is allowed (the model can read them and retry);
  wire endpoints snap exactly onto pins, so a connection cannot silently miss.
- W15 memory: callers may pass `default_size` (the studio reads it from the user's memory store).
- Realism (first principles, learned the hard way): geometry is drawn PERFECT first (true arcs, orthogonal
  wires, exact pins), then ONE smooth warp field (page-long sine drift + a whisper of rotation) displaces the
  whole drawing coherently — the same point always moves the same way, so collinear stays collinear and joints
  stay joined. Per-segment random jitter does the opposite: every run bows its own way, corners kink, hooks
  cross at pins. Pressure varies per stroke (landing -> body -> lift-off) for pen feel without moving geometry.

Items (page points, y down; components first, wires reference their pins):
  {"kind": "and", "id": "g1", "at": [x, y], "rot": 0|90|180|270, "size": 1.0, "label": "Y"}
  {"kind": "wire", "from": "g1.out", "to": "g2.in1", "via": [[x, y], ...]}   (no via -> auto elbow)
  {"kind": "wire", "points": [[x, y], ...]}
  {"kind": "path", "points": [[x, y], ...], "sharp": false}
  {"kind": "text", "text": "5V", "at": [x, y]}                                (baseline anchor)
`rot` 0/90/180/270 points the output right/down/left/up. Pin names per kind are in `_COMPONENTS`.
"""

from __future__ import annotations

import math
import random
from typing import Any

from notability_ai.handwriting import hbar_bank
from notability_ai.handwriting.route1_bank import _pts_to_catmull_bezier_stroke

BASE_WIDTH = 0.5977

# ------------------------------------------------------------------ hand strokes


def _pressure(t: float, rng: random.Random) -> float:
    return max(0.55, hbar_bank.pressure_env(t) + rng.uniform(-0.04, 0.04))


class _Warp:
    """One smooth displacement field for a whole drawing: page-scale sine drift + a whisper of rotation.

    Coherence is the point (see module docstring): identical input points always map to identical outputs, so
    wires meet pins and corners stay closed no matter how many strokes share them."""

    def __init__(self, rng: random.Random):
        self.rot = rng.uniform(-0.0025, 0.0025)
        self.cx, self.cy = 306.0, 396.0
        self.dx = [(rng.uniform(140, 300), rng.uniform(0, 2 * math.pi), rng.uniform(0.25, 0.5)) for _ in range(2)]
        self.dy = [(rng.uniform(140, 300), rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 0.55)) for _ in range(2)]
        self.diag = (rng.uniform(180, 340), rng.uniform(0, 2 * math.pi), rng.uniform(0.2, 0.4))

    def __call__(self, x: float, y: float) -> tuple[float, float]:
        dx = sum(a * math.sin(2 * math.pi * y / ln + p) for ln, p, a in self.dx)
        dx += self.diag[2] * math.sin(2 * math.pi * (x + y) / self.diag[0] + self.diag[1])
        dy = sum(a * math.sin(2 * math.pi * x / ln + p) for ln, p, a in self.dy)
        rx, ry = x - self.cx, y - self.cy
        c, s = math.cos(self.rot), math.sin(self.rot)
        return (self.cx + rx * c - ry * s + dx, self.cy + rx * s + ry * c + dy)


def _seg_pts(a: tuple[float, float], b: tuple[float, float], rng: random.Random, warp: _Warp) -> list[tuple[float, float, float]]:
    """One straight run a->b: the perfect segment subdivided, then warped coherently."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(2, int(length / 6.0))
    pts: list[tuple[float, float, float]] = []
    for i in range(n + 1):
        t = i / n
        x, y = warp(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        pts.append((x, y, _pressure(t, rng)))
    return pts


def _path_pts(points, rng: random.Random, warp: _Warp, sharp: bool = False) -> list[tuple[float, float, float]]:
    """Perfect polyline/curve points subdivided, then warped as one coherent field (see _Warp)."""
    dense: list[tuple[float, float]] = []
    for a, b in zip(points, points[1:]):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 5.0))
        leg = [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]
        dense.extend(leg if not dense else leg[1:])
        if sharp and b is not points[-1]:
            dense.append(b)  # duplicated vertex: Catmull passes closer to a sharp corner
    dense = [warp(x, y) for x, y in dense]
    n = len(dense)
    return [(x, y, _pressure(i / (n - 1) if n > 1 else 0.0, rng)) for i, (x, y) in enumerate(dense)]


def _stroke(pts, width: float = BASE_WIDTH) -> dict[str, Any]:
    """Dense (x, y, pressure) points -> canonical engine stroke (raw_bezier + width + dur_ms)."""
    if len(pts) < 2:
        pts = [pts[0], (pts[0][0] + 0.1, pts[0][1], pts[0][2])] if pts else [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)]
    arc = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    cat = _pts_to_catmull_bezier_stroke([(float(x), float(y), float(w)) for x, y, w in pts])
    return {
        "raw_bezier": (cat["ox"], cat["oy"], [tuple(s) for s in cat["segs"]]),
        "width": width,
        "dur_ms": int(max(70, min(700, arc * 6))),
    }


def _seg_stroke(a, b, rng: random.Random, warp: _Warp) -> dict[str, Any]:
    return _stroke(_seg_pts(a, b, rng, warp))


def _quad(p0, c, p1, n: int = 7) -> list[tuple[float, float]]:
    out = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1]
        out.append((x, y))
    return out


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 9) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


# ------------------------------------------------------------------ components (local coords, rot 0 = output right)
# Each renderer returns (paths, pins); paths are (points, sharp, width_scale).

Pt = tuple[float, float]
PathSpec = tuple[list[Pt], bool, float]


def _two_term(body: list[PathSpec], half: float) -> tuple[list[PathSpec], dict[str, Pt]]:
    return body, {"a": (-half, 0.0), "b": (half, 0.0)}


def _resistor() -> tuple[list[PathSpec], dict[str, Pt]]:
    pts = [(-34, 0), (-25, 0), (-20, -7), (-12, 7), (-4, -7), (4, 7), (12, -7), (20, 7), (25, 0), (34, 0)]
    return _two_term([(pts, True, 1.0)], 34)


def _resistor_iec() -> tuple[list[PathSpec], dict[str, Pt]]:
    rect = [(-15, -6), (15, -6), (15, 6), (-15, 6), (-15, -6)]
    return _two_term([([(-34, 0), (-15, 0)], False, 1.0), (rect, True, 1.0), ([(15, 0), (34, 0)], False, 1.0)], 34)


def _capacitor() -> tuple[list[PathSpec], dict[str, Pt]]:
    paths = [([(-30, 0), (-4, 0)], False, 1.0), ([(-4, -11), (-4, 11)], False, 1.0), ([(4, -11), (4, 11)], False, 1.0), ([(4, 0), (30, 0)], False, 1.0)]
    return _two_term(paths, 30)


def _inductor() -> tuple[list[PathSpec], dict[str, Pt]]:
    pts: list[Pt] = [(-30, 0), (-20, 0)]
    for cx in (-15, -5, 5, 15):
        pts += _arc(cx, 0, 5, math.pi, 0.0, 6)[1:]
    pts.append((30, 0))
    return _two_term([(pts, False, 1.0)], 30)


def _diode_body() -> list[PathSpec]:
    tri = [(-8, -10), (10, 0), (-8, 10), (-8, -10)]
    return [(tri, True, 1.0), ([(10, -12), (10, 12)], False, 1.0), ([(-30, 0), (-8, 0)], False, 1.0), ([(10, 0), (30, 0)], False, 1.0)]


def _diode() -> tuple[list[PathSpec], dict[str, Pt]]:
    return _two_term(_diode_body(), 30)


def _led() -> tuple[list[PathSpec], dict[str, Pt]]:
    paths = _diode_body()
    for ox, oy in ((0, 0), (9, 7)):
        tip = (6 + ox, -18 + oy)
        paths.append(([(tip[0] - 7, tip[1] + 7), tip], False, 1.0))
        paths.append(([(tip[0] - 6, tip[1] + 1), tip, (tip[0] + 1, tip[1] + 6)], True, 1.0))
    return _two_term(paths, 30)


def _battery() -> tuple[list[PathSpec], dict[str, Pt]]:
    paths = [([(-30, 0), (0, 0)], False, 1.0), ([(0, -13), (0, 13)], False, 1.0), ([(7, -6), (7, 6)], False, 1.8), ([(7, 0), (30, 0)], False, 1.0)]
    return _two_term(paths, 30)


def _circle_arrow() -> list[Pt]:
    return _arc(0, 0, 11, 0, 2 * math.pi, 24)


def _current_source() -> tuple[list[PathSpec], dict[str, Pt]]:
    paths = [
        (_circle_arrow(), False, 1.0),
        ([(0, 7), (0, -7)], False, 1.0),
        ([(-4, -2), (0, -7), (4, -2)], True, 1.0),
        ([(-30, 0), (-11, 0)], False, 1.0),
        ([(11, 0), (30, 0)], False, 1.0),
    ]
    return _two_term(paths, 30)


def _opamp() -> tuple[list[PathSpec], dict[str, Pt]]:
    tri = [(-16, -22), (20, 0), (-16, 22), (-16, -22)]
    paths = [(tri, True, 1.0), ([(-30, -11), (-16, -11)], False, 1.0), ([(-30, 11), (-16, 11)], False, 1.0), ([(20, 0), (34, 0)], False, 1.0)]
    return paths, {"in_minus": (-30, -11), "in_plus": (-30, 11), "out": (34, 0)}


def _ground() -> tuple[list[PathSpec], dict[str, Pt]]:
    paths = [([(0, -20), (0, 0)], False, 1.0), ([(-13, 0), (13, 0)], False, 1.0), ([(-8, 5), (8, 5)], False, 1.0), ([(-3, 10), (3, 10)], False, 1.0)]
    return paths, {"top": (0, -20)}


def _node() -> tuple[list[PathSpec], dict[str, Pt]]:
    return [(_arc(0, 0, 2.4, 0, 2 * math.pi, 10), False, 2.2)], {"c": (0, 0)}


def _and_body() -> list[Pt]:
    pts: list[Pt] = [(-17, -17), (-17, 17), (0, 17)]
    pts += _arc(0, 0, 17, math.pi / 2, -math.pi / 2, 12)[1:]
    pts.append((-17, -17))
    return pts


def _or_body(extra_arc: bool) -> list[list[Pt]]:
    left = _quad((-17, 17), (-5, 0), (-17, -17))[::-1]  # bottom -> top along the concave side
    top = _quad((-17, -17), (-1, -18), (17, 0))
    bottom = _quad((17, 0), (-1, 18), (-17, 17))
    paths = [left + top[1:] + bottom[1:]]
    if extra_arc:
        paths.append(_quad((-21, -17), (-12, 0), (-21, 17)))
    return paths


def _gate(kind: str) -> tuple[list[PathSpec], dict[str, Pt]]:
    bubble = kind in ("nand", "nor", "xnor", "not")
    base = {"and": "and", "nand": "and", "or": "or", "nor": "or", "xor": "xor", "xnor": "xor"}[kind]
    if base == "and":
        body = [_and_body()]
    elif base == "or":
        body = _or_body(False)
    else:
        body = _or_body(True)
    paths: list[PathSpec] = [(body[0], False, 1.0)]
    paths += [(p, False, 1.0) for p in body[1:]]
    x_in = -31 if base == "xor" else -29
    paths.append(([(x_in, -8), (-16, -8)], False, 1.0))  # overlap the body edge 1pt: hands join, never just touch
    paths.append(([(x_in, 8), (-16, 8)], False, 1.0))
    if bubble:
        paths.append((_arc(21, 0, 4.5, 0, 2 * math.pi, 12), False, 1.0))
        paths.append(([(25.5, 0), (37, 0)], False, 1.0))
        out = (37, 0)
    else:
        paths.append(([(17, 0), (29, 0)], False, 1.0))
        out = (29, 0)
    return paths, {"in1": (x_in, -8), "in2": (x_in, 8), "out": out}


def _not() -> tuple[list[PathSpec], dict[str, Pt]]:
    tri = [(-15, -15), (15, 0), (-15, 15), (-15, -15)]
    paths = [(tri, True, 1.0), (_arc(19, 0, 4.5, 0, 2 * math.pi, 12), False, 1.0), ([(-27, 0), (-15, 0)], False, 1.0), ([(23.5, 0), (35, 0)], False, 1.0)]
    return paths, {"in": (-27, 0), "out": (35, 0)}


def _buffer() -> tuple[list[PathSpec], dict[str, Pt]]:
    tri = [(-15, -15), (15, 0), (-15, 15), (-15, -15)]
    paths = [(tri, True, 1.0), ([(-27, 0), (-15, 0)], False, 1.0), ([(15, 0), (27, 0)], False, 1.0)]
    return paths, {"in": (-27, 0), "out": (27, 0)}


_COMPONENTS = {
    "and": _gate("and"),
    "or": _gate("or"),
    "nand": _gate("nand"),
    "nor": _gate("nor"),
    "xor": _gate("xor"),
    "xnor": _gate("xnor"),
    "not": _not(),
    "buffer": _buffer(),
    "resistor": _resistor(),
    "resistor_iec": _resistor_iec(),
    "capacitor": _capacitor(),
    "inductor": _inductor(),
    "diode": _diode(),
    "led": _led(),
    "battery": _battery(),
    "current_source": _current_source(),
    "opamp": _opamp(),
    "ground": _ground(),
    "node": _node(),
}
KINDS = sorted(_COMPONENTS)
ALL_KINDS = KINDS + ["wire", "path", "text"]


def _xf(p: Pt, at: Pt, rot: int, size: float) -> Pt:
    x, y = p[0] * size, p[1] * size
    for _ in range((rot // 90) % 4):  # one 90-degree step (y down): output right -> down -> left -> up
        x, y = -y, x
    return (at[0] + x, at[1] + y)


def _pair(v: Any, what: str) -> Pt:
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)):
        raise ValueError(f"{what} must be [x, y] numbers, got {v!r}")
    return (float(v[0]), float(v[1]))


def _points(v: Any, what: str) -> list[Pt]:
    if not (isinstance(v, list) and len(v) >= 2):
        raise ValueError(f"{what} needs at least 2 points [[x,y],...], got {v!r}")
    return [_pair(p, what) for p in v]


def _orthogonalize(pts: list[Pt]) -> list[Pt]:
    """Manhattan-ize a points wire: a diagonal leg gets an axis-aligned elbow (hand drafting is orthogonal;
    a slanted segment between two snapped pins reads as a mistake, an elbow reads as routing)."""
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        if abs(b[0] - a[0]) > 0.5 and abs(b[1] - a[1]) > 0.5:
            out.append((b[0], a[1]) if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else (a[0], b[1]))
        out.append(b)
    return out


def _seg_rect_chord(p: Pt, q: Pt, rect: tuple[float, float, float, float]) -> float:
    """Length of the part of segment p-q inside the rect (shrunk 1pt), 0 if none (Liang-Barsky clip)."""
    x0, y0, x1, y1 = rect[0] + 1, rect[1] + 1, rect[2] - 1, rect[3] - 1
    if x0 >= x1 or y0 >= y1:
        return 0.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for _pp, _qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if _pp == 0:
            if _qq < 0:
                return 0.0
        else:
            _r = _qq / _pp
            if _pp < 0:
                t0 = max(t0, _r)
            else:
                t1 = min(t1, _r)
            if t0 > t1:
                return 0.0
    return (t1 - t0) * math.hypot(dx, dy)


def _seg_hits_rect(p: Pt, q: Pt, rect: tuple[float, float, float, float]) -> bool:
    """True if segment p-q passes through the rect INTERIOR (rect shrunk 1pt: edge grazes don't count)."""
    x0, y0, x1, y1 = rect[0] + 1, rect[1] + 1, rect[2] - 1, rect[3] - 1
    if x0 >= x1 or y0 >= y1:
        return False
    if (x0 < p[0] < x1 and y0 < p[1] < y1) or (x0 < q[0] < x1 and y0 < q[1] < y1):
        return True

    def _orient(a: Pt, b: Pt, c: Pt) -> int:
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 0) - (v < 0)

    def _proper_cross(a: Pt, b: Pt, c: Pt, d: Pt) -> bool:
        return _orient(a, b, c) * _orient(a, b, d) < 0 and _orient(c, d, a) * _orient(c, d, b) < 0

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return any(_proper_cross(p, q, corners[i], corners[(i + 1) % 4]) for i in range(4))


def build(items: list[Any], rng: random.Random, default_size: float = 1.0, known_pins: dict[str, dict[str, list[float]]] | None = None) -> dict[str, Any]:
    """Render diagram items to (strokes, pins, labels, wires, descriptions). Raises ValueError with a
    model-readable message (allowed kinds/pins listed) on the first invalid item. `known_pins` carries
    components drawn in EARLIER draw calls (the document's pin registry), so a one-wire repair can use
    pin refs instead of recomputed coordinates; pins defined in this call take precedence."""
    if not isinstance(items, list) or not items:
        raise ValueError(f"draw needs a non-empty items list; kinds: {ALL_KINDS}")
    strokes: list[dict[str, Any]] = []
    pins: dict[str, dict[str, list[float]]] = {}
    labels: list[dict[str, Any]] = []
    wires: list[list[Pt]] = []
    descriptions: list[str] = []
    counters: dict[str, int] = {}
    groups: list[dict[str, Any]] = []  # per-item stroke ranges: each item becomes its own block downstream
    comp_rects: list[tuple[str, tuple[float, float, float, float]]] = []  # (cid, body bbox) perfect coords: clearance + defect detection
    wire_refs: list[str] = []  # parallel to wires: "a.out->b.in" for pin-ref wires, "points" otherwise
    warp = _Warp(rng)  # one coherent hand field for the whole drawing (see module docstring)

    def pin_ref(ref: Any) -> Pt:
        if isinstance(ref, (list, tuple)):  # a free end, e.g. where an input signal enters
            return _pair(ref, "wire endpoint")
        every = {**(known_pins or {}), **pins}
        if not isinstance(ref, str):
            raise ValueError(f"wire endpoint {ref!r} must be 'g1.out' (component id + pin) or [x, y]")
        cid, _, pin = ref.rpartition(".")
        if not cid and ref in every and len(every[ref]) == 1:  # a one-pin part (node, ground) needs no pin name
            cid, pin = ref, next(iter(every[ref]))
        if not cid:
            raise ValueError(f"wire endpoint {ref!r} must be 'g1.out' (component id + pin) or [x, y]; component ids: {sorted(every)}")
        for src in (pins, known_pins or {}):  # this call first, then the page registry from earlier draws
            if cid in src:
                if pin not in src[cid]:
                    raise ValueError(f"{cid} has no pin {pin!r}; its pins: {sorted(src[cid])}")
                x, y = src[cid][pin]
                return (x, y)
        known_ids = sorted({*pins, *(known_pins or {})})
        raise ValueError(f"unknown component {cid!r} in {ref!r}; defined ids: {known_ids} (define components before wires, in this draw or an earlier one)")

    for item in items:
        _start = len(strokes)
        _cid: str | None = None  # component id when this item is a component (its block tracks it for move)
        _net: dict[str, Any] | None = None  # electrical meaning of the item (circuit_sim reads it back)
        if not isinstance(item, dict):
            raise ValueError(f'each item must be an object like {{"kind": "and", "at": [x, y]}}, got {item!r}')
        kind = str(item.get("kind", "")).strip().lower()
        if kind in _COMPONENTS:
            paths_spec, pins_local = _COMPONENTS[kind]
            at = _pair(item.get("at"), f"{kind}.at")
            rot = item.get("rot", 0)
            if not (isinstance(rot, int) and not isinstance(rot, bool) and rot % 90 == 0):
                raise ValueError(f"{kind}.rot must be 0, 90, 180 or 270 (output right/down/left/up), got {rot!r}")
            size = float(item.get("size", default_size))
            if not 0.3 <= size <= 3.0:
                raise ValueError(f"{kind}.size must be between 0.3 and 3.0, got {size}")
            counters[kind] = counters.get(kind, 0) + 1
            cid = str(item.get("id") or f"{kind}{counters[kind]}")
            _cid = cid
            _net = {"gate": kind}
            if cid in pins:
                raise ValueError(f"duplicate component id {cid!r}; ids: {sorted(pins)}")
            pins[cid] = {name: list(_xf(p, at, rot, size)) for name, p in pins_local.items()}
            _world_all: list[Pt] = []
            for pts, sharp, ws in paths_spec:
                world = [_xf(p, at, rot, size) for p in pts]
                _world_all.extend(world)
                strokes.append(_stroke(_seg_pts(world[0], world[1], rng, warp) if len(world) == 2 else _path_pts(world, rng, warp, sharp), BASE_WIDTH * ws))
            if _world_all:
                _rect = (min(p[0] for p in _world_all), min(p[1] for p in _world_all), max(p[0] for p in _world_all), max(p[1] for p in _world_all))
                comp_rects.append((cid, _rect))
            if item.get("label"):
                if item.get("label_off") is not None:
                    off = _pair(item["label_off"], f"{kind}.label_off")
                    anchor = (at[0] + off[0], at[1] + off[1])
                elif "out" in pins[cid]:
                    o = pins[cid]["out"]
                    anchor = (o[0] + 8 * size, o[1] - 4)  # baseline above the output wire: glyphs sit on it, not across it
                elif "b" in pins[cid]:  # two-terminal: label above the body in LOCAL frame (rotates with the part)
                    anchor = _xf((12, -13), at, rot, size)
                else:
                    anchor = (at[0] + 12 * size, at[1] + 5)
                labels.append({"text": str(item["label"]), "x": anchor[0], "y": anchor[1]})  # warped after clearance below
            descriptions.append(f"{kind} {cid}")
        elif kind == "wire":
            if item.get("points") is not None:
                pts = _points(item["points"], "wire.points")
                # Endpoint pin-snap: a points wire whose end lands within 24pt of a real pin was AIMED at
                # that pin (model arithmetic rounds) — snap it exact instead of leaving a visible gap.
                _all_pins = [tuple(v) for _pp in {**(known_pins or {}), **pins}.values() for v in _pp.values()]
                for _end_i in (0, -1):
                    _p = pts[_end_i]
                    _best_d, _best_xy = 24.0, None
                    for _xy in _all_pins:
                        _d = math.hypot(_p[0] - _xy[0], _p[1] - _xy[1])
                        if _d <= _best_d:
                            _best_d, _best_xy = _d, _xy
                    if _best_xy is not None:
                        pts[_end_i] = _best_xy
                pts = _orthogonalize(pts)
            elif item.get("from") is not None and item.get("to") is not None:
                a, b = pin_ref(item["from"]), pin_ref(item["to"])
                if item.get("via"):
                    pts = [a, *[_pair(p, "wire.via") for p in item["via"]], b]
                elif abs(a[1] - b[1]) < 0.5 or abs(a[0] - b[0]) < 0.5:
                    pts = [a, b]
                else:  # auto elbow channel: midpoint first, else around the bodies (program computes, model doesn't)
                    mx = (a[0] + b[0]) / 2
                    _lo_y, _hi_y = min(a[1], b[1]), max(a[1], b[1])

                    _cands = [mx, max(a[0], b[0]) + 26, min(a[0], b[0]) - 26, a[0] - 26, b[0] + 26]
                    ch = mx
                    for _cand in dict.fromkeys(_cands):
                        if not any(x0 - 2 < _cand < x1 + 2 and _lo_y < y1 + 2 and _hi_y > y0 - 2 for _cid2, (x0, y0, x1, y1) in comp_rects):
                            ch = _cand
                            break
                    pts = [a, (ch, a[1]), (ch, b[1]), b]
            else:
                raise ValueError('wire needs {from, to} pin refs (e.g. "g1.out") or {points: [[x,y],...]}')
            wires.append(pts)
            _net = {"wire": [[float(p[0]), float(p[1])] for p in pts]}
            wire_refs.append(f"{item.get('from')}->{item.get('to')}" if item.get("from") else "points")
            for p, q in zip(pts, pts[1:]):
                if math.hypot(q[0] - p[0], q[1] - p[1]) >= 1.0:
                    strokes.append(_seg_stroke(p, q, rng, warp))
            descriptions.append(f"wire {pts[0]}->{pts[-1]}" if len(pts) > 1 else "wire")
        elif kind == "path":
            pts = _points(item.get("points"), "path.points")
            strokes.append(_stroke(_path_pts(pts, rng, warp, sharp=bool(item.get("sharp", False)))))
            descriptions.append(f"path {len(pts)} pts")
        elif kind == "text":
            at = _pair(item.get("at"), "text.at")
            labels.append({"text": str(item.get("text", "")), "x": at[0], "y": at[1]})  # warped after clearance below
            descriptions.append(f"text {item.get('text', '')!r}")
        else:
            raise ValueError(f"unknown diagram kind {kind!r}; components: {KINDS}; plus wire, path, text")
        if len(strokes) > _start:  # one item = one repair unit: its strokes become one block in the document
            groups.append({"what": descriptions[-1], "range": [_start, len(strokes)], "cid": _cid, "net": _net})

    # Deterministic defect detection (perfect coords): the geometry is all here, so wire-through-body
    # crossings are REPORTED instead of left for the model to spot by eye. Rects are shrunk 1pt so pin
    # leads lying on a body edge never false-trigger; a wire ending at a pin starts outside its body.
    _seg_crosses_rect = _seg_hits_rect

    defects: list[dict[str, Any]] = []
    for _wi, _wpts in enumerate(wires):
        for _cid2, _rect in comp_rects:
            # Chord-through-body rule: grazing a rect or ending at the part's own pin lead (<=14pt of
            # interior travel) is connection; traversing the body (>20pt, or >14pt without ending at
            # the part's own pin) is a crossing — including arriving at its pin THROUGH the symbol.
            _own_pins = [tuple(v) for v in (pins.get(_cid2) or {}).values()] + [tuple(v) for v in (known_pins or {}).get(_cid2, {}).values()]
            _ends_at_own_pin = any(abs(p[0] - px) <= 2 and abs(p[1] - py) <= 2 for p in (_wpts[0], _wpts[-1]) for px, py in _own_pins)
            _worst = max((_seg_rect_chord(p, q, _rect) for p, q in zip(_wpts, _wpts[1:])), default=0.0)
            if _worst > 20 or (_worst > 14 and not _ends_at_own_pin):
                defects.append({"kind": "wire_crosses_body", "wire": wire_refs[_wi], "component": _cid2})
        # Self-crossing: non-adjacent legs of the same wire proper-crossing (a loop routed over itself).
        _segs_w = list(zip(_wpts, _wpts[1:]))

        def _orient2(a: Pt, b: Pt, c: Pt) -> int:
            _v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            return (_v > 0) - (_v < 0)

        if any(
            _orient2(a, b, c) * _orient2(a, b, d) < 0 and _orient2(c, d, a) * _orient2(c, d, b) < 0
            for _i, (a, b) in enumerate(_segs_w)
            for c, d in _segs_w[_i + 2 :]
        ):
            defects.append({"kind": "wire_self_crossing", "wire": wire_refs[_wi]})

    # Short detection: two DIFFERENT nets sharing a collinear segment (overlapping identical runs) —
    # the classic feedback-trunk mistake, invisible to crossing tests.
    def _collinear_overlap(p: Pt, q: Pt, r: Pt, s: Pt) -> float:
        _dp = (q[0] - p[0], q[1] - p[1])
        _ds = (s[0] - r[0], s[1] - r[1])
        _len = math.hypot(*_dp)
        if _len == 0 or abs(_dp[0] * _ds[1] - _dp[1] * _ds[0]) > 1e-6:
            return 0.0
        if abs((r[0] - p[0]) * _dp[1] - (r[1] - p[1]) * _dp[0]) / _len > 0.75:
            return 0.0
        _ux, _uy = _dp[0] / _len, _dp[1] / _len
        _tr = (r[0] - p[0]) * _ux + (r[1] - p[1]) * _uy
        _ts = (s[0] - p[0]) * _ux + (s[1] - p[1]) * _uy
        return max(0.0, min(_len, max(_tr, _ts)) - max(0.0, min(_tr, _ts)))

    _tagged = [(_wi, p, q) for _wi, _wpts in enumerate(wires) for p, q in zip(_wpts, _wpts[1:])]
    _short_pairs: set[tuple[int, int]] = set()
    for _i in range(len(_tagged)):
        for _j in range(_i + 1, len(_tagged)):
            _wi, _p, _q = _tagged[_i]
            _wj, _r, _s = _tagged[_j]
            if _collinear_overlap(_p, _q, _r, _s) > 3:
                _short_pairs.add((min(_wi, _wj), max(_wi, _wj)))
    defects.extend({"kind": "wires_short", "wires": [wire_refs[a], wire_refs[b]]} for a, b in sorted(_short_pairs))

    # Label clearance (perfect coords, before warp): anchors chosen blind (defaults / model guesses) that
    # would sit on a component body or a wire get nudged to the first nearby free spot. The label box model
    # (baseline-12 .. baseline+2, glyphs mostly above baseline) keeps the default above-the-wire gate label
    # (baseline 4pt over its output wire) from false-triggering. A label still hitting after every nudge
    # is reported as a defect instead of silently sitting on the ink.
    _segs = [(p, q) for _pts in wires for p, q in zip(_pts, _pts[1:])]

    def _label_hits(x: float, y: float, text: str) -> bool:
        box = (x - 2, y - 12, x + 2 + 7.5 * len(text), y + 2)
        for _cid2, (x0, y0, x1, y1) in comp_rects:
            if box[0] < x1 + 2 and box[2] > x0 - 2 and box[1] < y1 + 2 and box[3] > y0 - 2:
                return True
        for (ax, ay), (bx, by) in _segs:
            if box[0] < max(ax, bx) + 2 and box[2] > min(ax, bx) - 2 and box[1] < max(ay, by) + 2 and box[3] > min(ay, by) - 2:
                return True
        return False

    for lab in labels:
        _placed = False
        for dx, dy in ((0, 0), (0, -16), (0, 16), (-16, 0), (16, 0), (0, -30), (0, 30), (-30, 0), (30, 0), (0, -44), (0, 44)):
            if not _label_hits(lab["x"] + dx, lab["y"] + dy, lab["text"]):
                lab["x"] += dx
                lab["y"] += dy
                _placed = True
                break
        if not _placed:
            defects.append({"kind": "label_on_ink", "text": lab["text"]})
        lab["x"], lab["y"] = warp(lab["x"], lab["y"])
    return {"strokes": strokes, "pins": pins, "labels": labels, "wires": wires, "descriptions": descriptions, "groups": groups, "defects": defects}
