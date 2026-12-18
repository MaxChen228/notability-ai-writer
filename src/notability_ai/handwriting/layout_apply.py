"""Apply the user's layout bank to an engine-rendered line (P2c).

A post-pass over the engine's own output: strokes are grouped into units (card glyphs / constructs, with their
structural level `lvl`), relations are found with the SAME code that measured the user (`layout_stats._relations`),
and each measured quantity is moved by the bank's residual (user - engine) for its context:

  size        base glyphs scaled by exp(size_res) about (left edge, baseline)
  script_size script groups scaled about their own left/centre
  script_dx   script group (and everything after it) shifted horizontally
  script_dy   script group shifted vertically
  gap         next unit (and everything after it) shifted horizontally  — base level, word gaps and scripts
              (inside a text word scaled by 1 - join rate: see the |T note in apply);
              gaps inside fractions/radicals (|F) and stacked limits are left to the engine (not modelled)

Residuals are the shrinkage estimates (bias correction) plus, optionally, a share of the user's own spread:
value = estimate + variability * (one of the user's samples for that context - estimate). The fitted samples
include fit noise (per-sample MAE ~2x the class bias), so variability=1 (full resampling) overshoots the user's
true spread; variability is set on the bank (`bank.variability`, default 0 = medians only) and tuned on held-out
lines (layout_eval.sweep). The engine's own small random jitter stays. All lengths are converted with the line's engine x-height, defined exactly as in
layout_stats (`_xh` over base-level letters/digits), falling back to bank `_meta.xe_per_fs` * fontsize.
Coordinates are local to the rendered fragment: baseline y = 0, y down.
"""

from __future__ import annotations

import random

import numpy as np

from notability_ai.handwriting import engine_knobs
from notability_ai.handwriting import layout_stats as S
from notability_ai.handwriting.strokes import stroke_pts

SKIP_GAP_TAGS = ("|F",)  # inside fractions/radicals: shifting siblings would break centring against the bar


def _xform(st: dict, k: float, cx: float, cy: float, dx: float, dy: float) -> dict:
    """Scale by k about (cx, cy), then translate by (dx, dy)."""
    if "raw_bezier" in st:
        ox, oy, cmds = st["raw_bezier"]
        ncmds = [("M", c[1] * k, c[2] * k, c[3]) if c[0] == "M" else ("C", c[1] * k, c[2] * k, c[3] * k, c[4] * k, c[5] * k, c[6] * k, c[7]) for c in cmds]
        return {**st, "raw_bezier": (cx + (ox - cx) * k + dx, cy + (oy - cy) * k + dy, ncmds)}
    return {**st, "pts": [(cx + (x - cx) * k + dx, cy + (y - cy) * k + dy, w) for x, y, w in st["pts"]]}


class Line:
    """Units of one rendered line: stroke indices, ink points, level path, symbol."""

    def __init__(self, strokes: list[dict]):
        self.strokes = list(strokes)
        self.units: list[dict] = []
        for si, st in enumerate(self.strokes):
            gid, sym = st.get("gid"), st.get("sym")
            pts = stroke_pts(st)
            if len(pts) < 1:
                continue
            if gid is not None and self.units and self.units[-1]["gid"] == gid:
                u = self.units[-1]
                u["si"].append(si)
                u["pts"] = np.vstack([u["pts"], pts])
            else:
                self.units.append(
                    {
                        "i": len(self.units),
                        "gid": gid,
                        "sym": sym if gid is not None else "_struct",
                        "lvl": st.get("lvl", ""),
                        "spb": bool(st.get("spb")),
                        "si": [si],
                        "pts": pts,
                        "unit_ok": True,
                        "split_with": [],
                    }
                )
        self.refresh()

    def refresh(self) -> None:
        for u in self.units:
            p = u["pts"]
            u["eng_box"] = u["real_box"] = [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]

    def move(self, idx: list[int], k: float = 1.0, cx: float = 0.0, cy: float = 0.0, dx: float = 0.0, dy: float = 0.0):
        for i in idx:
            u = self.units[i]
            for si in u["si"]:
                self.strokes[si] = _xform(self.strokes[si], k, cx, cy, dx, dy)
            u["pts"] = np.column_stack([cx + (u["pts"][:, 0] - cx) * k + dx, cy + (u["pts"][:, 1] - cy) * k + dy])
        self.refresh()


def _group(units: list[dict], j: int) -> list[int]:
    """Unit j plus the following units nested at or below its level (its script group / script's own scripts)."""
    L = S._eff(units[j]["lvl"])
    out = [j]
    for k in range(j + 1, len(units)):
        if S._eff(units[k]["lvl"]).startswith(L) and S._eff(units[k]["lvl"]) != L[:-1]:
            out.append(k)
        else:
            break
    return out


def apply(strokes: list[dict], bank: S.LayoutBank, fontsize: float, report: dict | None = None, rng: random.Random | None = None) -> list[dict]:
    """Return new strokes with the user's layout residuals applied (see module doc)."""
    alpha = float(getattr(bank, "variability", 0.0) or 0.0)
    rng = rng or random.Random(0)
    line = Line(strokes)
    U = line.units
    if len(U) < 2:
        return strokes
    meta = bank.data.get("_meta", {})
    flat = set(meta.get("flat", []))
    xe = S._xh(U, "eng_box") or meta.get("xe_per_fs", 0.0) * fontsize
    if not xe:
        return strokes
    n_moves = {"size": 0, "gap": 0, "script": 0}
    follow = engine_knobs.current().accent_follow

    def est(q: str, ctx: list[str]) -> float | None:
        v, _ = bank.estimate(q + "_res", ctx)
        if v is None or alpha <= 0:
            return v
        s = bank.sample(q + "_res", ctx, rng)
        return v if s is None else v + alpha * (s - v)

    # 1. base glyph sizes. Letters/digits scale about (left, baseline); other glyphs (brackets, operators,
    #    punctuation) about (left, vertical centre) so they stay on the math axis. Big operators and structs are
    #    left alone (their limits/parts are placed relative to them). Later units shift by the width change.
    for u in U:
        sub = S.subclass(u["sym"])
        if not S._is_base(u) or sub in ("word", "struct", "accent", "bigop") or u["sym"] == "_struct":
            continue
        r = est("size", S.chain((u["sym"],)))
        if r is None or abs(r) < 1e-3:
            continue
        k = float(np.exp(np.clip(r, -0.4, 0.4)))
        b = list(u["eng_box"])
        old_w = b[2] - b[0]
        line.move([u["i"]], k=k, cx=b[0], cy=0.0 if sub in S.LETTER_SUBS else (b[1] + b[3]) / 2)
        if u["i"] + 1 < len(U):
            line.move(list(range(u["i"] + 1, len(U))), dx=old_w * (k - 1.0))
        if follow and u["i"] + 1 < len(U) and S.subclass(U[u["i"] + 1]["sym"]) == "accent":
            # the base's accent (\vec, \hat, ...) keeps its clearance above the rescaled base and stays centred on it
            nb = u["eng_box"]
            line.move([u["i"] + 1], dx=0.5 * (nb[0] + nb[2] - b[0] - b[2]) - old_w * (k - 1.0), dy=nb[1] - b[1])
        n_moves["size"] += 1

    rels = list(S._relations(U))  # structural: depends on level paths only, so computed once

    # 2. scripts, per base: every script group is placed relative to its base on its own (siblings such as the
    #    sub and sup of x_i^2 do not push each other); the rest of the line then shifts ONCE by the change of the
    #    base's script-cluster right edge. Innermost bases first, so nested scripts are settled before their group.
    by_base: dict[int, list[tuple[str, int]]] = {}
    for rel, p, u, _, _ in rels:
        if rel in ("sup", "sub"):
            by_base.setdefault(p["i"], []).append((rel, u["i"]))
    for bi in sorted(by_base, key=lambda i: -len(S._eff(U[i]["lvl"]))):
        p = U[bi]
        groups = [(rel, j, _group(U, j)) for rel, j in by_base[bi]]
        cluster = sorted({g for _, _, grp in groups for g in grp})
        old_right = max(U[g]["eng_box"][2] for g in cluster)
        for rel, j, grp in groups:
            u = U[j]
            ctx = [f"{rel}|{c}" for c in S.chain((p["sym"], u["sym"]))]
            gb = [
                min(U[g]["eng_box"][0] for g in grp),
                min(U[g]["eng_box"][1] for g in grp),
                max(U[g]["eng_box"][2] for g in grp),
                max(U[g]["eng_box"][3] for g in grp),
            ]
            k, dx, dy = 1.0, 0.0, 0.0
            if u["sym"] not in flat and S.subclass(u["sym"]) in S.LETTER_SUBS:
                r = est("script_size", ctx)
                es = S._h(u["eng_box"]) / S._ratio(u["sym"]) / xe
                if r is not None and es > 0:
                    k = float(np.clip((es + r) / es, 0.6, 1.6))
            rdx = est("script_dx", ctx)
            dx = (rdx or 0.0) * xe
            if S.classify_symbol(p["sym"]) not in ("descender", "full_descender"):
                dy = (est("script_dy", ctx) or 0.0) * xe
            line.move(grp, k=k, cx=gb[0], cy=(gb[1] + gb[3]) / 2, dx=dx, dy=dy)
            n_moves["script"] += 1
        new_right = max(U[g]["eng_box"][2] for g in cluster)
        if cluster[-1] + 1 < len(U):
            line.move(list(range(cluster[-1] + 1, len(U))), dx=new_right - old_right)

    # 3. same-level gaps, in reading order. Each shift moves the unit and everything after it, so a pair's
    #    current distance is unaffected by earlier shifts. Skipped: fraction/radical parts (centred on the bar)
    #    and stacked limits (centred under/over their operator).
    for rel, p, u, _, _ in rels:
        if rel != "hz":
            continue
        tag = S._level_tag(u["lvl"])
        if tag in SKIP_GAP_TAGS or any(c in S._eff(u["lvl"]) for c in "ou"):
            continue
        j = u["i"]
        group_right = max([U[g]["eng_box"][2] for g in range(p["i"], j)])
        space = u.get("spb") or (("t" in p["lvl"] or "t" in u["lvl"]) and (u["eng_box"][0] - group_right) / xe > S.SPACE_XH)
        ctx = S.chain((p["sym"], u["sym"]), tag + ("|sp" if space else ""))
        r = est("gap", ctx)
        if r is not None and tag == "|T" and not space:
            # Inside a word the bank's gap is measured on the pairs the user did NOT join; joined pairs (rate
            # `join`) have ~no gap and the engine cannot join, so apply the expected value over both cases.
            jr, _ = bank.estimate("join", S.chain((p["sym"], u["sym"]), tag))  # a rate: no "_res", no sampling
            r *= 1.0 - (jr or 0.0)
        if r is not None:
            line.move(list(range(j, len(U))), dx=r * xe)
            n_moves["gap"] += 1
    if report is not None:
        report.update(n_moves, xe=round(xe, 3))
    return line.strokes
