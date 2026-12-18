"""Variant confusability filter: decision rule, OCR alignment, cache keying, and the bank seam (knob variant_filter)."""

import json

import numpy as np
import pytest

from notability_ai.handwriting import engine_knobs, variant_filter
from notability_ai.handwriting.route1_bank import LosslessPersonalBank
from notability_ai.paths import CARD

CLASSES = ["A", "B", "C"]
LOW = variant_filter.LOGP_FLOOR


def _logp(rows):
    """rows of {symbol: probability} -> (N, 3) log-probabilities (unlisted classes at the floor)."""
    L = np.full((len(rows), len(CLASSES)), LOW)
    for i, r in enumerate(rows):
        for s, p in r.items():
            L[i, CLASSES.index(s)] = np.log(p)
    return L


def _decide(labels, canon, personal=None, ocr=None, min_keep=1, **kw):
    personal = personal if personal is not None else _logp([{s: 0.99} for s in labels])
    return variant_filter.decide(
        np.array(labels), CLASSES, [canon, personal], ocr, None, kw.get("tau", 1.0), kw.get("delta", 3.0), kw.get("ratio", 0.5), min_keep
    )


def test_cross_symbol_confusable_is_excluded():
    labels = ["A"] * 6 + ["B"] * 6
    rows = [{"A": 0.98}] * 5 + [{"A": 0.2, "B": 0.75}] + [{"B": 0.98}] * 6  # one A variant reads as B
    ex, why = _decide(labels, _logp(rows))
    assert ex.tolist() == [False] * 5 + [True] + [False] * 6
    assert why[0]["sym"] == "A" and why[0]["canon"]["as"] == "B"


def test_bimodal_symbol_loses_its_off_shape_mode():
    """Half of A's variants read as C (the ∇ drawn like D case): the reference is A's median, so they still go."""
    labels = ["A"] * 10
    rows = [{"A": 0.95}] * 6 + [{"A": 0.3, "C": 0.6}] * 4
    ex, _ = _decide(labels, _logp(rows))
    assert ex.tolist() == [False] * 6 + [True] * 4


def test_inherent_ambiguity_excludes_nothing():
    """Every variant of A reads half as B (0 / O, comma / apostrophe): nothing is a variant defect."""
    labels = ["A"] * 8
    rows = [{"A": 0.45 + 0.01 * k, "B": 0.5 - 0.01 * k} for k in range(8)]
    ex, _ = _decide(labels, _logp(rows))
    assert not ex.any()


def test_unreadable_symbol_excludes_nothing():
    """A stranger cannot read any of A's variants (the user's G): floor + relative rule keep them all."""
    labels = ["A"] * 6
    rows = [{"B": 0.3 + 0.05 * k, "C": 0.2} for k in range(6)]
    ex, _ = _decide(labels, _logp(rows))
    assert not ex.any()


def test_min_keep_restores_least_flagged():
    """3 of 4 variants flagged (two by the canon reader, one by the personal one): the 2 least severe come back."""
    labels = ["A"] * 4
    canon = _logp([{"A": 0.98}, {"A": 0.98}, {"A": 0.1, "B": 0.9}, {"A": 0.01, "B": 0.99}])
    personal = _logp([{"A": 0.98}, {"A": 0.1, "C": 0.9}, {"A": 0.98}, {"A": 0.98}])
    ex, _ = _decide(labels, canon, personal)
    assert ex.tolist() == [False, True, True, True]
    ex, why = _decide(labels, canon, personal, min_keep=3)
    assert ex.tolist() == [False, True, False, False] and why[0]["personal"]["as"] == "C"


def test_ocr_reader_flags_relative_to_best_variants():
    labels = ["A"] * 5 + ["B"] * 5
    ocr = np.array([1.0, 1.0, 0.85, 1.0, 0.3] + [0.0, 0.15, 0.0, 0.15, 0.0])
    ex, why = _decide(labels, _logp([{s: 0.99} for s in labels]), ocr=ocr)
    assert ex.tolist() == [False] * 4 + [True] + [False] * 5  # B: OCR never reads it, so no variant is worse
    assert "ocr" in why[0]


def test_ocr_alignment_and_equivalence():
    assert variant_filter.ocr_read_at("By Gauss law", "By Yauss law", 3) == "Y"
    assert variant_filter.ocr_read_at("a n b", "a h b", 2) == "h"
    assert variant_filter.ocr_read_at("We 1ot it", "We lot it", 3) == "l"
    assert variant_filter.ocr_match("l", "1") and variant_filter.ocr_match("C", "c") and variant_filter.ocr_match("0", "O")
    assert not variant_filter.ocr_match("Y", "G") and not variant_filter.ocr_match("h", "n")
    assert variant_filter.ocr_symbol("G") and not variant_filter.ocr_symbol("∇") and not variant_filter.ocr_symbol("th")


def test_thin_and_splat():
    bar = np.zeros((20, 40), bool)
    bar[8:13, 5:35] = True
    sk = variant_filter._thin(bar)
    assert 0 < sk.sum() < bar.sum() and sk[:, 15:25].sum(0).max() == 1  # one pixel wide in the middle
    r = variant_filter.splat(np.c_[np.linspace(0, 10, 50), np.linspace(0, 20, 50)])
    assert r.shape == (variant_filter.RS, variant_filter.RS) and 0.0 <= r.min() and r.max() == 1.0


def test_cache_is_keyed_by_card_content(tmp_path, monkeypatch):
    card = tmp_path / "card.json"
    card.write_text('{"symbols": {}}', encoding="utf-8")
    cache = tmp_path / "vf.npz"
    built = []

    def fake_build(card_path, cache_path):
        built.append(1)
        a = {"card_key": np.array(variant_filter._sha(card_path)), "x": np.array(len(built))}
        variant_filter._save(cache_path, a)
        return a

    monkeypatch.setattr(variant_filter, "build_card", fake_build)
    monkeypatch.setattr(variant_filter, "_MEM", {})
    variant_filter.card_scores(card, cache)
    variant_filter._MEM.clear()
    variant_filter.card_scores(card, cache)  # from disk
    assert len(built) == 1
    card.write_text('{"symbols": {"x": []}}', encoding="utf-8")  # card-sync -> rebuilt
    assert int(variant_filter.card_scores(card, cache)["x"]) == 2


def test_knob_validation_and_legacy():
    assert engine_knobs.DEFAULT.variant_filter == "on" and engine_knobs.LEGACY["variant_filter"] == "off"
    with pytest.raises(ValueError):
        engine_knobs.from_mapping({"variant_filter": "maybe"})
    with pytest.raises(ValueError):
        engine_knobs.from_mapping({"vf_min_keep": 0})


@pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")
def test_bank_never_draws_an_excluded_variant(monkeypatch):
    bank = LosslessPersonalBank(str(CARD), seed=5)
    ids = [v["id"] for v in bank.bank["x"]]
    bad = frozenset(ids[:7])
    monkeypatch.setattr(variant_filter, "card_decision", lambda path, kn=None: (bad, []))
    assert [v["id"] for v in bank.drawable("x")] == ids[7:]
    real = lambda picks: {i for i in picks if not i.startswith("child_")}  # bred children: parents from the same pool
    assert real(bank.pick_size_matched("x", 10.0)["id"] for _ in range(200)) == set(ids[7:])
    with engine_knobs.use({"variant_filter": "off"}):
        assert len(bank.drawable("x")) == len(ids)
        assert real(bank.pick_size_matched("x", 10.0)["id"] for _ in range(300)) & bad


@pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")
def test_wild_pool_is_filtered_before_wild_min(tmp_path, monkeypatch):
    card = json.loads(CARD.read_text(encoding="utf-8"))
    vs = [{**v, "id": f"wild_t{i}", "source": "wild", "wild": {"note": "n"}} for i, v in enumerate(card["symbols"]["x"][:3])]
    wild = tmp_path / "wild.json"
    wild.write_text(json.dumps({"symbols": {"x": vs}}), encoding="utf-8")
    monkeypatch.setattr(variant_filter, "wild_decision", lambda c, w, kn=None: (frozenset({"wild_t0"}), []))
    bank = LosslessPersonalBank(str(CARD), seed=2)
    with engine_knobs.use({"p_wild": 1.0, "wild_min": 2, "wild_card": str(wild)}):
        assert {bank.pick_size_matched("x", 10.0)["id"] for _ in range(12)} == {"wild_t1", "wild_t2"}
    with engine_knobs.use({"p_wild": 1.0, "wild_min": 3, "wild_card": str(wild)}):  # 2 left < wild_min: card only
        assert all(bank.pick_size_matched("x", 10.0).get("source") != "wild" for _ in range(12))


@pytest.mark.skipif(not variant_filter.VARIANT_FILTER.exists(), reason="variant filter cache not built")
def test_shipped_card_decision_keeps_every_symbol_usable():
    card = json.loads(CARD.read_text(encoding="utf-8"))
    ex, _ = variant_filter.card_decision(CARD, engine_knobs.DEFAULT)
    for sym, vs in card["symbols"].items():
        assert sum(v["id"] not in ex for v in vs) >= min(engine_knobs.DEFAULT.vf_min_keep, len(vs)), sym
