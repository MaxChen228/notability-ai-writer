"""Wild in-context bank (knob p_wild): off by default, used when on, never fed by opt/audit notes."""

import json

import numpy as np
import pytest

from notability_ai.handwriting import engine_knobs, wild_bank
from notability_ai.handwriting.naturalness import note_split
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.paths import CARD


@pytest.fixture
def tiny_wild(tmp_path):
    card = json.loads(CARD.read_text(encoding="utf-8"))
    vs = [{**v, "id": f"wild_t{i}", "source": "wild", "wild": {"note": "n"}} for i, v in enumerate(card["symbols"]["x"][:3])]
    p = tmp_path / "wild.json"
    p.write_text(json.dumps({"symbols": {"x": vs, "y": vs[:1]}}), encoding="utf-8")
    return p


def test_p_wild_default_off_and_on(tiny_wild):
    assert engine_knobs.DEFAULT.p_wild == 0.0
    bank = LosslessPersonalBank(str(CARD), seed=1)
    assert all(bank.pick_size_matched("x", 10.0).get("source") != "wild" for _ in range(20))
    with engine_knobs.use({"p_wild": 1.0, "wild_min": 2, "wild_card": str(tiny_wild), "variant_filter": "off"}):  # pool mechanics only
        picks = [bank.pick_size_matched("x", 10.0) for _ in range(6)]
        assert all(v["source"] == "wild" and "_anchor_y" in v and "_ink" in v for v in picks)
        assert len({v["id"] for v in picks[:3]}) == 3  # LRU cycles through the pool
        assert bank.pick_size_matched("y", 10.0).get("source") != "wild"  # below wild_min -> card
        sts, bb = bank.make_glyph_placer()("x", 0.0, 0.0, 13.0, 6.0, 9.0, 0.0, 0.0)
        assert sts and bb[2] > bb[0]


def test_select_pool_and_accept_rules():
    syms = {"a": [{}] * 30, "b": [{}] * 25, "c": [{}] * 5}
    assert list(wild_bank.select_pool(syms, 20, 0)) == ["a", "b"]
    assert list(wild_bank.select_pool(syms, 20, 1)) == ["a"]
    assert not wild_bank.accepted("x", -0.99)  # classifier top-1 was another symbol
    assert wild_bank.accepted("A", 0.75) and not wild_bank.accepted("A", 0.6)
    assert not wild_bank.accepted("x", 0.75) and wild_bank.accepted("x", 0.9)  # x is in a confusable set


def test_strokes_cohere_rejects_swallowed_neighbour():
    bar = np.array([[0.0, 5.0], [10.0, 5.0]])
    stem = np.array([[5.0, 0.0], [5.2, 10.0]])
    paren = np.array([[14.0, 0.0], [16.0, 5.0], [14.0, 10.0]])
    assert wild_bank.strokes_cohere([bar, stem])  # '+'
    assert not wild_bank.strokes_cohere([bar, stem, paren])  # a '+' that swallowed a neighbouring ')'


@pytest.mark.skipif(not wild_bank.WILD_CARD.exists(), reason="no wild card built")
def test_wild_card_only_harvest_notes():
    obj = json.loads(wild_bank.WILD_CARD.read_text(encoding="utf-8"))
    notes = {v["wild"]["note"] for vs in obj["symbols"].values() for v in vs}
    assert notes and all(note_split(n) == "harvest" for n in notes)
