"""Process-global engine knobs: tunable constants that experiments / `nbw score --knobs` override.

Every field's default reproduces the shipped engine exactly (tests/test_golden.py pins that), so a knob
only changes output when someone sets it. Engine code reads `current()` at call time, never caches it.

Sources, in increasing precedence:
  1. defaults (the dataclass)
  2. env NBW_KNOBS='{"damp_gain": 0.5}' (read once at import; inherited by worker processes)
  3. `set_knobs(...)` / `with use(...)` (e.g. `nbw score --knobs '<json>'`)
Unknown keys are an error (a typo must not silently evaluate the baseline).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

ENV = "NBW_KNOBS"
SIZE_MATCH_MODES = ("off", "units", "uniform")


@dataclass(frozen=True)
class Knobs:
    # route1_bank: intra-symbol variant height variation kept around the symbol median
    # (scale = 1 + damp_gain * (variant_h / median_h - 1), clipped to 1 +- damp_clip)
    damp_gain: float = 0.25
    damp_clip: float = 0.05
    # route1_bank pick_size_matched variant preference. "off": legacy (page-pt target height vs card-unit variant
    # height, so in practice always the 6 smallest variants); "units": target converted to card units
    # (target_h / sc_global); "uniform": no size preference (any variant outside the LRU window).
    size_match_fix: str = "off"
    # route1_bank per-glyph rigid jitter, iid per bank glyph, truncated at jit_trunc SDs (0 = off):
    # log-scale SD, rotation SD (rad, about the glyph anchor), vertical offset SD (em = font size).
    # Horizontal offsets are not jittered here: tex_box_engine re-anchors every glyph box at its ink minx.
    jit_ls: float = 0.0
    jit_rot: float = 0.0
    jit_dy: float = 0.0
    jit_trunc: float = 2.5

    # route1_bank + wild_bank (E3): probability that a glyph is drawn from the wild in-context bank (the user's own
    # fast in-line glyphs harvested from harvest-split notes) instead of the card; 0 = card only (shipped behaviour).
    p_wild: float = 0.0
    wild_min: int = 20  # a symbol uses the wild bank only with at least this many accepted wild variants
    wild_top: int = 0  # > 0: only the wild_top symbols with the most wild variants (0 = every eligible symbol)
    wild_card: str = "e3_wild_card.json"  # wild card file (relative to data/penmark_card, or absolute)

    # E2 hand-drawn horizontal bars (hbar_bank): "off" | "bank" (harvested real bar residuals)
    hbar_mode: str = "off"
    # residual blend: 0 = straight chord, 1 = the harvested stroke as written
    hbar_amp: float = 1.0
    # where bank bars apply: "all" | "rules" (fraction bar, radical overbar, overline, arrow shafts) | "glyphs" (card = - + ...)
    hbar_scope: str = "all"

    def __post_init__(self) -> None:
        if self.size_match_fix not in SIZE_MATCH_MODES:
            raise ValueError(f"knob size_match_fix: expected one of {SIZE_MATCH_MODES}, got {self.size_match_fix!r}")
        if self.jit_trunc <= 0.0:
            raise ValueError(f"knob jit_trunc must be > 0, got {self.jit_trunc!r}")
        if self.hbar_mode not in ("off", "bank"):
            raise ValueError(f"knob hbar_mode must be 'off' or 'bank', got {self.hbar_mode!r}")
        if self.hbar_scope not in ("all", "rules", "glyphs"):
            raise ValueError(f"knob hbar_scope must be 'all', 'rules' or 'glyphs', got {self.hbar_scope!r}")

    def hbar(self, scope: str) -> bool:
        """Bank bars are on for `scope` ("rules" or "glyphs")."""
        return self.hbar_mode == "bank" and self.hbar_scope in ("all", scope)


DEFAULT = Knobs()


def from_mapping(d: Mapping[str, Any] | None, base: Knobs = DEFAULT) -> Knobs:
    d = dict(d or {})
    known = {f.name: f for f in fields(Knobs)}
    bad = sorted(set(d) - set(known))
    if bad:
        raise ValueError(f"unknown engine knob(s) {bad}; known: {sorted(known)}")
    return replace(base, **{k: _coerce(k, getattr(base, k), v) for k, v in d.items()})


def _coerce(name: str, cur: Any, v: Any) -> Any:
    """JSON -> field type: lists become tuples, ints become floats; anything else must already match."""
    if isinstance(cur, tuple) and isinstance(v, list | tuple):
        return tuple(v)
    if isinstance(cur, float) and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if not isinstance(v, type(cur)) or (isinstance(v, bool) != isinstance(cur, bool)):
        raise ValueError(f"knob {name}: expected {type(cur).__name__}, got {v!r}")
    return v


def from_json(s: str | None, base: Knobs = DEFAULT) -> Knobs:
    if not s or not s.strip():
        return base
    d = json.loads(s)
    if not isinstance(d, dict):
        raise ValueError(f"{ENV} / --knobs must be a JSON object, got {type(d).__name__}")
    return from_mapping(d, base)


_current: Knobs = from_json(os.environ.get(ENV))


def current() -> Knobs:
    return _current


def set_knobs(k: Knobs | Mapping[str, Any] | None) -> Knobs:
    """Replace the process-global knobs (a mapping is applied on top of the defaults); returns the previous ones."""
    global _current
    prev = _current
    _current = k if isinstance(k, Knobs) else from_mapping(k)
    return prev


@contextmanager
def use(k: Knobs | Mapping[str, Any] | None) -> Iterator[Knobs]:
    prev = set_knobs(k)
    try:
        yield _current
    finally:
        set_knobs(prev)


def overrides(k: Knobs | None = None) -> dict[str, Any]:
    """Only the fields that differ from the defaults (what to log next to a score)."""
    k = k or _current
    return {n: v for n, v in asdict(k).items() if v != getattr(DEFAULT, n)}
