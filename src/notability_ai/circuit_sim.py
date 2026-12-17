"""Gate-level simulation of the circuit AS DRAWN: connectivity comes from the wires on the paper, not from what
the model says it drew, so a missing, shorted or misrouted wire changes the truth table.

Wires connect where an end touches a pin or another wire (a T junction); a plain crossing does not. Values are
0, 1 or unknown (None). Every gate has one unit of delay, so latches and flip-flops keep state between steps and
races / oscillation show up instead of being solved away.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

Pt = tuple[float, float]
TOL = 1.5  # pt: pin and wire coordinates are exact engine geometry
MAX_ROUNDS = 200
MAX_TABLE_INPUTS = 6
GATES = frozenset({"and", "or", "nand", "nor", "xor", "xnor", "not", "buffer"})


def _gate(kind: str, vals: list[int | None]) -> int | None:
    if kind in ("not", "buffer"):
        v = vals[0]
        return None if v is None else (1 - v if kind == "not" else v)
    if kind in ("and", "nand"):
        v = 0 if 0 in vals else None if None in vals else 1
    elif kind in ("or", "nor"):
        v = 1 if 1 in vals else None if None in vals else 0
    else:
        v = None if None in vals else sum(vals) % 2
    return None if v is None else (1 - v if kind in ("nand", "nor", "xnor") else v)


def _on_segment(p: Pt, a: Pt, b: Pt) -> bool:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if not length2 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy) <= TOL


def _nets(pins: dict[str, Pt], wires: list[list[Pt]]) -> dict[str, int]:
    """pin ref -> net number (union-find over wires and pins)."""
    parent: dict[Any, Any] = {}

    def find(x: Any) -> Any:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: Any, b: Any) -> None:
        parent[find(a)] = find(b)

    for i, w in enumerate(wires):
        for end in (w[0], w[-1]):
            for ref, p in pins.items():
                if math.hypot(end[0] - p[0], end[1] - p[1]) <= TOL:
                    union(("w", i), ("p", ref))
            for j, other in enumerate(wires):
                if i != j and any(_on_segment(end, a, b) for a, b in zip(other, other[1:])):
                    union(("w", i), ("w", j))
    numbers: dict[Any, int] = {}
    return {ref: numbers.setdefault(find(("p", ref)), len(numbers)) for ref in pins}


def simulate(
    components: dict[str, tuple[str, dict[str, Pt]]],
    wires: list[list[Pt]],
    inputs: dict[str, str],
    outputs: dict[str, str],
    steps: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    """components: id -> (kind, {pin: point}). inputs/outputs: signal name -> ONE pin ref on that net.
    steps: input values applied in order, state kept (sequential); omitted: full truth table (combinational)."""
    other = sorted({k for k, _ in components.values()} - GATES - {"node"})
    if other:
        raise ValueError(f"only logic gates can be simulated; found {other}")
    pins = {f"{cid}.{name}": tuple(p) for cid, (_, pp) in components.items() for name, p in pp.items()}
    if not pins:
        raise ValueError("no gates on this page")
    for what, table in (("input", inputs), ("output", outputs)):
        bad = {n: ref for n, ref in table.items() if ref not in pins}
        if not table or bad:
            raise ValueError(f"{what}s must map a name to a pin ref; unknown: {bad}; pins: {sorted(pins)}")
    net = _nets(pins, wires)
    gates = [(cid, kind, [net[f"{cid}.{p}"] for p in sorted(pp) if p != "out"], net[f"{cid}.out"]) for cid, (kind, pp) in components.items() if kind in GATES]
    driven = {out for *_, out in gates}
    sources = {name: net[ref] for name, ref in inputs.items()}

    problems: list[str] = []
    seen: dict[int, str] = {}
    for cid, _, _, out in gates:
        if out in seen:
            problems.append(f"outputs of {seen[out]} and {cid} are wired together")
        seen[out] = cid
    taken: dict[int, str] = {}
    for name, n in sources.items():
        if n in driven:
            problems.append(f"input {name} is on a net driven by {seen[n]}")
        if n in taken:
            problems.append(f"inputs {taken[n]} and {name} are shorted together")
        taken[n] = name
    for cid, kind, ins, _ in gates:
        pin_names = ["in"] if kind in ("not", "buffer") else ["in1", "in2"]
        problems += [f"{cid}.{p} is not connected to any input or gate output" for p, n in zip(pin_names, ins) if n not in driven and n not in taken]

    def settle(state: dict[int, int | None], values: dict[str, int]) -> bool:
        state.update({sources[n]: v for n, v in values.items()})
        for _ in range(MAX_ROUNDS):
            changed = {out: v for _, kind, ins, out in gates if (v := _gate(kind, [state.get(n) for n in ins])) != state.get(out)}
            if not changed:
                return True
            state.update(changed)
        state.update(dict.fromkeys(changed))  # still toggling: unknown
        return False

    def row(state: dict, values: dict, stable: bool) -> dict[str, Any]:
        out = {name: "?" if (v := state.get(net[ref])) is None else v for name, ref in outputs.items()}
        return {**values, **out, **({} if stable else {"oscillates": True})}

    rows = []
    if steps is None:
        if len(inputs) > MAX_TABLE_INPUTS:
            raise ValueError(f"a truth table is limited to {MAX_TABLE_INPUTS} inputs; give steps instead")
        for bits in itertools.product((0, 1), repeat=len(inputs)):
            values, state = dict(zip(inputs, bits)), {}
            rows.append(row(state, values, settle(state, values)))
    else:
        state, held = {}, {}
        for step in steps:
            unknown = sorted(set(step) - set(inputs))
            if unknown or any(v not in (0, 1) for v in step.values()):
                raise ValueError(f"each step maps input names {sorted(inputs)} to 0 or 1; got {step}")
            held.update(step)
            rows.append(row(state, dict(held), settle(state, held)))
    return {"problems": problems, "rows": rows}
