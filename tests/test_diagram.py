"""Diagram engine tests: component pins/rotation, pin-to-pin wires, error teaching, Document + session tool."""

import json
import random

import pytest

from notability_ai.handwriting.flow import Builder
from notability_ai.studio import diagram_engine
from notability_ai.studio.document import Document
from notability_ai.studio.session import Studio


def _build(items):
    return diagram_engine.build(items, random.Random(7))


def test_gate_pins_and_rotation():
    r = _build([{"kind": "and", "id": "g1", "at": [200, 200]}])
    p = r["pins"]["g1"]
    assert p["out"][0] > p["in1"][0] and p["in1"][1] < p["in2"][1] and p["out"][1] == 200
    assert r["strokes"] and all("raw_bezier" in s and s["width"] > 0 for s in r["strokes"])
    r90 = _build([{"kind": "and", "id": "g1", "at": [200, 200], "rot": 90}])
    q = r90["pins"]["g1"]
    assert q["out"][1] > 200 and abs(q["out"][0] - 200) < 1e-6  # output now points down
    assert q["in1"][0] > q["in2"][0]  # clockwise 90: the old top input (in1) now sits on the right
    rn = _build([{"kind": "nand", "id": "n1", "at": [200, 200]}])
    assert rn["pins"]["n1"]["out"][0] > _build([{"kind": "and", "at": [200, 200]}])["pins"]["and1"]["out"][0]  # bubble lead


def test_wire_snaps_to_pins_and_elbows():
    r = _build(
        [
            {"kind": "and", "id": "g1", "at": [150, 150]},
            {"kind": "resistor", "id": "r1", "at": [350, 250], "rot": 180, "label": "R1"},
            {"kind": "wire", "from": "g1.out", "to": "r1.a"},
        ]
    )
    wire = r["wires"][0]
    assert wire[0] == tuple(r["pins"]["g1"]["out"]) and wire[-1] == tuple(r["pins"]["r1"]["a"])
    assert len(wire) == 4 and wire[1][1] == wire[0][1] and wire[2][0] == wire[1][0]  # auto elbow: H-V-H
    assert r["labels"] and r["labels"][0]["text"] == "R1"
    straight = _build(
        [
            {"kind": "not", "id": "n1", "at": [100, 100]},
            {"kind": "wire", "from": "n1.out", "to": "n1.in", "via": [[260, 100]]},
        ]
    )
    assert straight["wires"][0][1] == (260, 100)


def test_errors_teach_the_model():
    with pytest.raises(ValueError, match="unknown diagram kind 'flux'"):
        _build([{"kind": "flux", "at": [0, 0]}])
    with pytest.raises(ValueError, match="components:"):
        _build([{"kind": "flux", "at": [0, 0]}])
    with pytest.raises(ValueError, match="has no pin 'oops'"):
        _build([{"kind": "and", "id": "g1", "at": [0, 0]}, {"kind": "wire", "from": "g1.oops", "to": "g1.out"}])
    with pytest.raises(ValueError, match="rot must be 0, 90, 180 or 270"):
        _build([{"kind": "and", "at": [0, 0], "rot": 45}])
    with pytest.raises(ValueError, match="defined ids"):
        _build([{"kind": "wire", "from": "ghost.out", "to": "ghost.out"}])


def test_hand_strokes_are_not_ruler_perfect():
    """Warp coherence (first-principles realism): one smooth field displaces the whole drawing, so a wire
    wanders a little off its chord, and two runs sharing a point land EXACTLY together — the joint cannot
    gap or kink, which per-segment jitter could never guarantee."""
    r = _build([{"kind": "wire", "points": [[100, 200], [260, 200], [260, 320]]}])

    def ends(st):
        ox, oy, cmds = st["raw_bezier"]
        last = [c for c in cmds if c[0] == "C"][-1]
        return (ox, oy), (ox + last[5], oy + last[6])

    (a0, a1), (b0, b1) = [ends(s) for s in r["strokes"][:2]]
    assert a1 == b0  # same input point -> same warp output: joints coincide by construction
    assert abs(a0[0] - 100) < 3 and abs(a1[1] - 200) < 3  # near the true corner, coherently shifted
    ox, oy, cmds = r["strokes"][0]["raw_bezier"]
    ys = [oy] + [oy + c[6] for c in cmds if c[0] == "C"]
    assert max(abs(y - 200) for y in ys) > 0.1  # hand drift present
    assert max(abs(y - 200) for y in ys) < 3.0  # but legible


def test_document_draw_erase_undo_export(tmp_path):
    doc = Document(tmp_path / "s")
    blks, rep = doc.draw(
        [
            {"kind": "buffer", "id": "b1", "at": [150, 120]},
            {"kind": "resistor", "id": "r1", "at": [320, 120], "label": "R=1k"},
            {"kind": "capacitor", "id": "c1", "at": [320, 260], "rot": 90},
            {"kind": "wire", "from": "b1.out", "to": "r1.a"},
            {"kind": "path", "points": [[430, 300], [470, 260], [500, 300]]},
        ]
    )
    # Local-repair granularity: one block per item plus one per label — never one monolith.
    assert len(blks) == 6 and len(rep["blocks"]) == 6
    assert [b["block"] for b in rep["blocks"]] == [b.id for b in blks]
    assert any(b["what"] == "label 'R=1k'" for b in rep["blocks"])
    assert rep["components"]["b1"]["out"] and rep["wires"] == 1
    paths = doc.ui_block(blks[0])["paths"]
    assert paths and all(p[0].startswith("M") for p in paths)
    out = doc.export_ntb(tmp_path / "e" / "d.ntb")
    assert out["strokes"] > 0
    reloaded = Document(tmp_path / "s")
    assert reloaded.blocks[0].strokes == blks[0].strokes and reloaded.blocks[0].bbox == blks[0].bbox
    # Moving the label touches ONLY the label block.
    lab = next(b for b in rep["blocks"] if b["what"] == "label 'R=1k'")
    before = {b.id: list(b.bbox) for b in doc.blocks}
    doc.move(lab["block"], 10.0, 5.0)
    for b in doc.blocks:
        want = [before[b.id][0] + 10, before[b.id][1] + 5, before[b.id][2] + 10, before[b.id][3] + 5] if b.id == lab["block"] else before[b.id]
        assert b.bbox == want
    # Erasing the label leaves the circuit intact; undo restores it.
    doc.erase(lab["block"])
    assert len(doc.blocks) == 5 and doc.undo() and len(doc.blocks) == 6


def test_session_draw_tool_and_memory_default(tmp_path):
    st = Studio("d", lambda: None, root=tmp_path, memory_path=tmp_path / "mem.json")
    items = [{"kind": "resistor", "id": "r1", "at": [200, 200]}]
    r1 = st.agent.tools.call("draw", json.dumps({"items": items}))
    assert r1.ok, r1.data
    w1 = r1.data["components"]["r1"]["b"][0] - r1.data["components"]["r1"]["a"][0]
    st.memory_remember("diagram.size", 2.0)
    r2 = st.agent.tools.call("draw", json.dumps({"items": items}))
    assert r2.ok, r2.data
    w2 = r2.data["components"]["r1"]["b"][0] - r2.data["components"]["r1"]["a"][0]
    assert abs(w2 - 2 * w1) < 1e-6  # remembered size from the memory panel applies
    bad = st.agent.tools.call("draw", json.dumps({"items": [{"kind": "flux", "at": [0, 0]}]}))
    assert not bad.ok and "components:" in str(bad.data)  # error teaches the allowed kinds
    assert len(st.doc.blocks) == 2


def test_pin_refs_resolve_across_draw_calls(tmp_path):
    """One-wire repair path: pins from an earlier draw call resolve by ref (no coordinate recomputation),
    the registry survives reload, follows a component move, and reverts on undo."""
    doc = Document(tmp_path / "s")
    _, rep = doc.draw([{"kind": "buffer", "id": "b1", "at": [150, 120]}, {"kind": "resistor", "id": "r1", "at": [320, 120]}])
    out_pin = rep["components"]["b1"]["out"]
    blks, rep2 = doc.draw([{"kind": "wire", "from": "b1.out", "to": "r1.a"}])  # separate call, pin refs only
    assert rep2["wires"] == 1 and len(blks) == 1 and blks[0].comp is None
    ox, oy, cmds = blks[0].strokes[0]["raw_bezier"]
    assert abs(ox - out_pin[0]) < 3 and abs(oy - out_pin[1]) < 3  # wire starts on the remembered pin (warp aside)
    comp_blk = next(b for b in doc.blocks if b.comp == "b1")
    doc.move(comp_blk.id, 10.0, 5.0)
    assert doc.pin_registry["b1"]["out"] == [out_pin[0] + 10, out_pin[1] + 5]  # registry follows the gate
    assert Document(tmp_path / "s").pin_registry["b1"]["out"] == [out_pin[0] + 10, out_pin[1] + 5]  # persisted
    doc.undo()
    assert doc.pin_registry["b1"]["out"] == out_pin  # undo restores pins too


def test_known_pins_engine_level_and_manhattan_points():
    known = {"a": {"out": [100.0, 200.0]}, "b": {"in": [300.0, 200.0]}}
    r = diagram_engine.build([{"kind": "wire", "from": "a.out", "to": "b.in"}], random.Random(7), known_pins=known)
    assert len(r["strokes"]) == 1 and r["wires"][0][0] == (100.0, 200.0)
    r2 = _build([{"kind": "wire", "points": [[100, 100], [220, 190], [320, 190]]}])
    pts = r2["wires"][0]
    assert len(pts) == 4  # diagonal leg gained an elbow
    for p, q in zip(pts, pts[1:]):
        assert p[0] == q[0] or p[1] == q[1]  # every leg axis-aligned


def test_write_missing_glyph_fail_fast(tmp_path):
    doc = Document(tmp_path / "s")
    with pytest.raises(ValueError, match="missing glyphs"):
        doc.write(["NAND gate 閘"])
    assert not doc.blocks  # nothing drawn, no dash placeholders on paper
    blk, _ = doc.write(["NAND gate"])  # builder still usable after the rejected call
    assert blk.strokes


def test_prose_word_gaps_render():
    """Regression: literal spaces in a plain line vanished in mathtext, merging words into one blob.
    Ink gaps at word boundaries must be much wider than inter-letter gaps."""
    b = Builder({"fontsize": 13.0, "seed": 1, "layout": True})
    sts, _, _ = b.line({"t": "bit falling edge"}, "probe", 0, 60.0, 560.0, 100.0, 0)
    spans = []
    for s in sts:
        ox, oy, cmds = s["raw_bezier"]
        xs = [ox] + [ox + c[1] for c in cmds if c[0] == "M"] + [ox + c[5] for c in cmds if c[0] == "C"]
        spans.append((min(xs), max(xs)))
    spans.sort()
    gaps, cur = [], None
    for a, z in spans:
        if cur is not None and a > cur:
            gaps.append(a - cur)
        cur = z if cur is None else max(cur, z)
    assert sum(1 for g in gaps if g >= 8.0) == 2  # exactly the two word boundaries
    # The space AFTER a command is its delimiter, not a word gap: dropping it merges \Phi d into \Phid.
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    sts2, _, _ = layout_latex_line_texbox(r"\Phi d_{Rj} + x y", 0.0, 100.0, b.bank, random.Random(1), fontsize=13.0)
    assert sts2


def test_label_clearance_nudges_off_wires_and_bodies():
    """A text label placed on a wire (or inside a gate body) is nudged to the first free spot instead of
    sitting on the ink; the default above-the-wire gate label is left alone."""
    r = _build(
        [
            {"kind": "and", "id": "g1", "at": [150, 150], "label": "X"},
            {"kind": "resistor", "id": "r1", "at": [350, 150], "rot": 180},
            {"kind": "wire", "from": "g1.out", "to": "r1.a"},  # horizontal at y=150
            {"kind": "text", "text": "HELLO", "at": [220, 150]},  # right on the wire
            {"kind": "text", "text": "IN", "at": [150, 150]},  # inside the gate body
        ]
    )
    by_text = {lab["text"]: lab for lab in r["labels"]}
    assert by_text["HELLO"]["y"] <= 140  # nudged up off the wire (warp aside, >=10pt clear)
    assert abs(by_text["IN"]["x"] - 150) > 20 or abs(by_text["IN"]["y"] - 150) > 20  # moved out of the body
    # Default gate label sits 4pt above its output wire by design: not a collision, must not be nudged away.
    assert abs(by_text["X"]["y"] - 146) < 4


def test_unsupported_env_teaching_error(tmp_path):
    doc = Document(tmp_path / "s")
    with pytest.raises(ValueError, match="unsupported environment 'array'.*Nothing was written"):
        doc.write([r"\begin{array}{c|c} a & b \end{array}"])
    assert not doc.blocks


def test_batch_erase_move_and_redraw_atomic(tmp_path):
    doc = Document(tmp_path / "s")
    blks, rep = doc.draw(
        [
            {"kind": "buffer", "id": "b1", "at": [150, 120]},
            {"kind": "resistor", "id": "r1", "at": [320, 120]},
            {"kind": "wire", "from": "b1.out", "to": "r1.a"},
        ]
    )
    ids = {b.lines[0]: b.id for b in blks}
    wire_id = ids["wire (183.0, 120.0)->(286.0, 120.0)"] if "wire (183.0, 120.0)->(286.0, 120.0)" in ids else blks[-1].id
    with pytest.raises(KeyError, match="nothing erased"):
        doc.erase_many([wire_id, "dead00"])
    assert len(doc.blocks) == 3  # atomic: the good id was NOT erased either
    gone = doc.erase_many([wire_id])
    assert len(gone) == 1 and len(doc.blocks) == 2
    b1 = next(b for b in doc.blocks if b.comp == "b1")
    r1 = next(b for b in doc.blocks if b.comp == "r1")
    before = {b.id: list(b.bbox) for b in doc.blocks}
    with pytest.raises(ValueError, match="listed twice"):
        doc.move_many([{"block": b1.id, "dx": 5, "dy": 0}, {"block": b1.id, "dx": 5, "dy": 0}])
    assert {b.id: list(b.bbox) for b in doc.blocks} == before  # nothing moved
    moved = doc.move_many([{"block": b1.id, "dx": 5, "dy": 7}, {"block": r1.id, "dx": -3, "dy": 0}])
    assert [b.id for b in moved] == [b1.id, r1.id]
    # Session-level redraw: bad items must not cost the old blocks (validate-before-erase).
    st = Studio("rw", lambda: None, root=tmp_path, memory_path=tmp_path / "mem2.json")
    d = st.agent.tools.call("draw", json.dumps({"items": [{"kind": "resistor", "id": "r9", "at": [200, 200]}]}))
    assert d.ok, d.data
    keep = st.doc.blocks[-1].id
    bad = st.agent.tools.call("redraw", json.dumps({"erase": [keep], "items": [{"kind": "flux", "at": [0, 0]}]}))
    assert not bad.ok and "components:" in str(bad.data)
    assert any(b.id == keep for b in st.doc.blocks)  # untouched
    good = st.agent.tools.call("redraw", json.dumps({"erase": [keep], "items": [{"kind": "capacitor", "id": "c9", "at": [260, 200]}]}))
    assert good.ok and good.data["erased"] == [keep] and not any(b.id == keep for b in st.doc.blocks)


def test_auto_elbow_avoids_component_bodies():
    """The midpoint channel would run through the blocker gate; the router must pick a clear channel."""
    r = _build(
        [
            {"kind": "and", "id": "g1", "at": [150, 150]},
            {"kind": "and", "id": "g2", "at": [233, 235]},  # blocker sitting on the midpoint channel
            {"kind": "resistor", "id": "r1", "at": [250, 320], "rot": 180},
            {"kind": "wire", "from": "g1.out", "to": "r1.a"},
        ]
    )
    a, b = r["pins"]["g1"]["out"], r["pins"]["r1"]["a"]
    pts = r["wires"][0]
    ch = pts[1][0]
    assert ch == pts[2][0]  # vertical channel
    assert not (233 - 34 < ch < 233 + 34)  # not through the blocker body
    assert ch == max(a[0], b[0]) + 26  # first clear candidate after the midpoint


def test_label_clearance_across_draw_calls(tmp_path):
    """A label drawn in a LATER call still dodges ink from earlier calls (page-level avoidance)."""
    doc = Document(tmp_path / "s")
    doc.draw([{"kind": "wire", "points": [[100, 200], [400, 200]]}])
    wire_bb = doc.blocks[-1].bbox
    blks, _ = doc.draw([{"kind": "text", "text": "HELLO", "at": [200, 200]}])  # right on the existing wire
    lab_bb = blks[0].bbox
    assert lab_bb[3] < wire_bb[1] - 4 or lab_bb[1] > wire_bb[3] + 4  # clear of the wire either side


def test_results_carry_view_region(tmp_path):
    st = Studio("vr", lambda: None, root=tmp_path, memory_path=tmp_path / "mem.json")
    d = st.agent.tools.call("draw", json.dumps({"items": [{"kind": "resistor", "id": "r1", "at": [200, 200]}]}))
    assert d.ok, d.data
    vr = d.data["view_region"]
    assert 0 <= vr[0] <= d.data["bbox"][0] and vr[2] >= d.data["bbox"][2] and vr[3] <= 792
    e = st.agent.tools.call("erase", json.dumps({"blocks": [d.data["block"]]}))
    assert e.ok and e.data["view_region"] and not st.doc.blocks


def test_wire_crossing_body_reported_as_defect():
    """Machine-checked defects: a wire through a gate body is reported by wire+component, pin-lead
    wires and clean routing report nothing (no false positives on the harness's own happy path)."""
    bad = _build(
        [
            {"kind": "and", "id": "g2", "at": [233, 235]},
            {"kind": "wire", "points": [[100, 235], [400, 235]]},  # straight through g2's body
        ]
    )
    assert {"kind": "wire_crosses_body", "wire": "points", "component": "g2"} in bad["defects"]
    good = _build(
        [
            {"kind": "and", "id": "g1", "at": [150, 150]},
            {"kind": "resistor", "id": "r1", "at": [350, 150]},  # a-pin on the left: wire approaches along the lead
            {"kind": "wire", "from": "g1.out", "to": "r1.a"},
        ]
    )
    assert good["defects"] == []
    # Arriving at a part's OWN pin through its symbol still counts (chord rule, not blanket exemption).
    thru = _build(
        [
            {"kind": "not", "id": "inv", "at": [233, 235]},
            {"kind": "wire", "points": [[400, 235], [204, 235]]},  # ends exactly at inv.in, via the triangle
        ]
    )
    assert {"kind": "wire_crosses_body", "wire": "points", "component": "inv"} in thru["defects"]
    loop = _build([{"kind": "wire", "points": [[100, 100], [300, 100], [300, 200], [150, 50]]}])
    assert {"kind": "wire_self_crossing", "wire": "points"} in loop["defects"]
    # Two nets sharing a collinear run = short; merely parallel neighbours are fine.
    shorted = _build(
        [
            {"kind": "wire", "points": [[100, 100], [100, 300], [300, 300]]},
            {"kind": "wire", "points": [[200, 300], [100, 300], [100, 150]]},  # shares the x=100 trunk
        ]
    )
    assert any(d["kind"] == "wires_short" for d in shorted["defects"])
    clean = _build(
        [
            {"kind": "wire", "points": [[100, 100], [100, 300]]},
            {"kind": "wire", "points": [[116, 120], [116, 280]]},  # parallel, 16pt apart: no short
        ]
    )
    assert clean["defects"] == []


def test_points_wire_endpoints_snap_to_pins():
    """Model-arithmetic endpoints near a pin snap EXACTLY onto it (no 20pt visible gap); far ends stay put."""
    r = _build(
        [
            {"kind": "and", "id": "g1", "at": [150, 150]},
            {"kind": "wire", "points": [[60, 142], [105, 142]]},  # ends 16pt short of g1.in1 (121,142)
            {"kind": "wire", "points": [[60, 400], [105, 400]]},  # nowhere near any pin: untouched
        ]
    )
    assert r["wires"][0][-1] == tuple(r["pins"]["g1"]["in1"])
    assert r["wires"][0][0] == (60.0, 142.0)
    assert r["wires"][1] == [(60.0, 400.0), (105.0, 400.0)]


def test_new_wire_over_existing_label_reported(tmp_path):
    """Cross-call defect: a wire drawn over an EARLIER label block is reported with that block's id."""
    doc = Document(tmp_path / "s")
    lab_blks, _ = doc.draw([{"kind": "text", "text": "HELLO", "at": [200, 200]}])
    _, rep = doc.draw([{"kind": "wire", "points": [[100, 200], [400, 200]]}])  # straight through the label
    defects = rep["warn"]["defects"]
    assert any(d["kind"] == "wire_crosses_label" and d["label_block"] == lab_blks[0].id for d in defects)
    _, rep2 = doc.draw([{"kind": "wire", "points": [[100, 320], [400, 320]]}])  # well clear of the label
    assert not any(d["kind"] == "wire_crosses_label" for d in rep2["warn"].get("defects", []))


def test_draw_label_missing_glyph_skipped_with_error(tmp_path):
    doc = Document(tmp_path / "s")
    blks, rep = doc.draw([{"kind": "resistor", "id": "r1", "at": [200, 200], "label": "R 閘"}])
    assert len(blks) == 1 and blks[0].comp == "r1"  # the part still draws...
    assert any("missing glyphs" in e for e in rep["warn"]["label_errors"])  # ...but the bad label is reported, not dashed
