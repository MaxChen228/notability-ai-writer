"""check_circuit: the truth table comes from the wires on the paper."""

from notability_ai.studio.document import Document


def _latch(doc):
    """NAND D latch: D, EN -> s (nand), r (nand with not D); q/qb cross-coupled."""
    items = [
        {"kind": "nand", "id": "s", "at": [200, 150]},
        {"kind": "nand", "id": "r", "at": [200, 350]},
        {"kind": "nand", "id": "q", "at": [360, 170]},
        {"kind": "nand", "id": "qb", "at": [360, 330]},
        {"kind": "not", "id": "inv", "at": [120, 300]},
        {"kind": "wire", "from": "inv.out", "to": "r.in1"},
        {"kind": "wire", "points": [[60, 142], [171, 142]]},
        {"kind": "wire", "points": [[80, 142], [80, 300], [93, 300]]},
        {"kind": "wire", "from": "s.in2", "to": "r.in2", "via": [[150, 158], [150, 358]]},
        {"kind": "wire", "from": "s.out", "to": "q.in1"},
        {"kind": "wire", "from": "r.out", "to": "qb.in2"},
        {"kind": "wire", "from": "q.out", "to": "qb.in1", "via": [[410, 170], [410, 250], [320, 250], [320, 322]]},
        {"kind": "wire", "from": "qb.out", "to": "q.in2", "via": [[420, 330], [420, 270], [310, 270], [310, 178]]},
    ]
    return doc.draw(items)


IN, OUT = {"D": "s.in1", "EN": "s.in2"}, {"Q": "q.out"}
STEPS = [{"D": 1, "EN": 1}, {"EN": 0}, {"D": 0}, {"EN": 1}, {"D": 1}]


def test_latch_follows_while_enabled_and_holds_otherwise(tmp_path):
    doc = Document(tmp_path / "s")
    _latch(doc)
    res = doc.check_circuit(0, IN, OUT, STEPS)
    assert res["problems"] == []
    assert [r["Q"] for r in res["rows"]] == [1, 1, 1, 0, 1]


def test_erased_and_moved_wires_count(tmp_path):
    doc = Document(tmp_path / "s")
    blocks, _ = _latch(doc)
    wire = next(b for b in blocks if b.net and "wire" in b.net and b.net["wire"][0][0] == 80)
    doc.move(wire.id, 0, 40)  # pulled off both its junction and the inverter pin
    assert any("inv.in" in p for p in doc.check_circuit(0, IN, OUT, STEPS)["problems"])
    doc.undo()
    doc.erase(wire.id)
    assert any("inv.in" in p for p in Document(tmp_path / "s").check_circuit(0, IN, OUT, STEPS)["problems"])


def test_combinational_truth_table(tmp_path):
    doc = Document(tmp_path / "s")
    doc.draw([{"kind": "xor", "id": "x", "at": [200, 200]}])
    rows = doc.check_circuit(0, {"a": "x.in1", "b": "x.in2"}, {"y": "x.out"})["rows"]
    assert [r["y"] for r in rows] == [0, 1, 1, 0]


def test_wire_endpoints_models_actually_write(tmp_path):
    doc = Document(tmp_path / "s")
    blocks, report = doc.draw([{"kind": "not", "id": "n1", "at": [200, 200]}, {"kind": "node", "id": "A", "at": [100, 200]}])
    assert report["blocks"][0]["id"] == "n1" and report["blocks"][0]["pins"] == ["in", "out"]
    doc.draw([{"kind": "wire", "from": "A", "to": f"{blocks[0].id}.in"}, {"kind": "wire", "from": "n1.out", "to": [300, 200]}])
    res = doc.check_circuit(0, {"a": "A.c"}, {"y": "n1.out"})
    assert res["problems"] == [] and [r["y"] for r in res["rows"]] == [1, 0]
