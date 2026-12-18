"""nbw fidelity gate, non-network parts: probe set, CRN rendering, line images, verdict parsing, majority, report."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from notability_ai.handwriting import fidelity as F
from notability_ai.paths import CARD

needs_card = pytest.mark.skipif(not CARD.exists(), reason="personal card (gitignored data/) not present")


def test_probe_set_is_stratified_latex_only():
    probes = F.load_probes()
    assert 100 <= len(probes) <= 140
    assert len({p["id"] for p in probes}) == len(probes)
    for p in probes:
        assert set(p) == {"id", "latex", "kind", "stratum", "tags"}
        assert isinstance(p["latex"], str) and p["latex"].strip()
        assert p["stratum"] in F.STRATA
    strata = {p["stratum"] for p in probes}
    assert strata == set(F.STRATA)
    stress = [p for p in probes if p["stratum"] == "stress"]
    assert len(stress) >= 12 and probes[: len(stress)] == stress  # stress lines first, so --n N always covers them
    joined = " ".join(p["latex"] for p in stress)
    for must in (r"\frac", r"\vec", r"\overline", r"\text{Integral", "=", r"\sqrt", r"\rightarrow"):
        assert must in joined
    assert F.load_probes(5) == probes[:5]


@pytest.mark.parametrize(
    "latex,kind,want",
    [
        (r"\frac{1}{2}=x^2", "math", {"math", "frac", "eq", "script"}),
        (r"\text{the result} \to 0", "mixed", {"mixed", "prose", "arrow"}),
        (r"\vec{B}\cdot\sqrt{2}", "math", {"math", "vec", "sqrt"}),
        (r"\text{at}", "en", {"en"}),  # too short to be prose
    ],
)
def test_tags(latex, kind, want):
    assert set(F.tags_of(latex, kind)) == want


def test_parse_verdicts_strict_and_tolerant():
    txt = (
        '```json\n{"lines":[{"i":2,"read":"a≈b","ok":false,"misread":["= reads as ≈"]},'
        '{"i":1,"read":"1/2","ok":true,"misread":[{"cat":"rule_as_arrow","what":"x"}]}]}\n```'
    )
    v = F.parse_verdicts(txt, 2)
    assert v[0] == {"read": "1/2", "ok": True, "misread": []}  # ok drops stray items
    assert v[1]["ok"] is False and v[1]["misread"] == [{"cat": "symbol_misread", "what": "= reads as ≈"}]
    v = F.parse_verdicts('{"lines":[{"i":1,"read":"x","ok":false,"misread":[{"cat":"nonsense","what":"y"}]}]}', 1)
    assert v[0]["misread"][0]["cat"] == "symbol_misread"
    v = F.parse_verdicts('{"lines":[{"i":1,"read":"x","ok":false,"misread":[]}]}', 1)
    assert v[0]["misread"] and not v[0]["ok"]
    with pytest.raises(ValueError):
        F.parse_verdicts('{"lines":[{"i":1,"read":"x","ok":true,"misread":[]}]}', 2)
    with pytest.raises(json.JSONDecodeError):
        F.parse_verdicts("not json", 1)
    assert F.parse_reads('{"lines":[{"i":2,"read":"b"},{"i":1,"read":"a"}]}', 2) == ["a", "b"]
    with pytest.raises(ValueError):
        F.parse_reads('{"lines":[{"i":1,"read":"a"}]}', 2)


def test_schema_categories_match():
    enum = F.SCHEMA["properties"]["lines"]["items"]["properties"]["misread"]["items"]["properties"]["cat"]["enum"]
    assert set(enum) == set(F.CATS) - {"render_fail"}
    assert F.DEFECT_CATS <= set(F.CATS)


def test_majority():
    ok = {"read": "r", "ok": True, "misread": []}
    arrow = {"read": "r", "ok": False, "misread": [{"cat": "rule_as_arrow", "what": "bar -> arrow"}]}
    split = {"read": "r", "ok": False, "misread": [{"cat": "word_split", "what": "equ at ion"}]}
    m = F.majority([ok, arrow, ok])
    assert m["ok"] and m["cats"] == [] and m["agree"] == pytest.approx(2 / 3)
    m = F.majority([arrow, arrow, split])
    assert not m["ok"] and m["cats"] == ["rule_as_arrow"]
    m = F.majority([arrow, split, ok])  # fails, no category reaches half -> all categories of the failing votes
    assert not m["ok"] and m["cats"] == ["rule_as_arrow", "word_split"]
    assert not F.majority([ok, arrow])["ok"]  # a tie is not a pass


def test_paired_and_line_image():
    d, se = F._paired(np.array([1.0, 1, 0, 0]), np.array([0.0, 1, 0, 0]))
    assert d == 0.25 and se == 0.25
    im = F.line_image([np.array([[0.0, 0.0], [10.0, 5.0]])])
    assert im.mode == "L" and im.size == (round(18 * F.PX_PER_PT), round(13 * F.PX_PER_PT))
    assert np.asarray(im).min() == 0
    assert Image.open(io.BytesIO(F.png_bytes(im))).size == im.size


@needs_card
def test_render_set_crn_and_knobs():
    probes = [p for p in F.load_probes() if p["id"] in ("stress00", "stress10")]
    a = F.render_set(probes, {}, [0, 1], None)
    assert [r["key"] for r in a] == ["0:stress00", "0:stress10", "1:stress00", "1:stress10"]
    assert all(r["strokes"] and r["png"] and r["sha"] for r in a)
    b = F.render_set(probes, {}, [0, 1], None)
    assert [r["sha"] for r in a] == [r["sha"] for r in b]  # same CRN key -> identical ink
    assert a[0]["sha"] != a[2]["sha"]  # different seed -> different ink
    c = F.render_set(probes, {"jit_dy": 0.075, "p_wild": 1.0}, [0], None)
    assert c[1]["sha"] != a[1]["sha"]
    assert F.render_set(probes, {}, [0], None, images=False)[0]["png"] is None


@needs_card
def test_offline_run_writes_sheet(tmp_path):
    res = F.run({"hbar_mode": "bank"}, n=3, seeds=1, vision=False, legib=False, out=tmp_path)
    assert res["vision"] is None and "pass" not in res and res["lines"] == 3
    assert Image.open(res["sheet"]).size[0] > 1000


def test_knobs_arg_inline_or_file(tmp_path):
    from notability_ai.cli import CliError, _knobs_arg

    f = tmp_path / "k.json"
    f.write_text('{"p_wild": 1.0}')
    assert _knobs_arg(str(f)).p_wild == 1.0
    assert _knobs_arg('{"p_wild": 0.5}').p_wild == 0.5
    with pytest.raises(CliError):
        _knobs_arg(str(tmp_path / "missing.json"))
    with pytest.raises(CliError):
        _knobs_arg('{"no_such_knob": 1}')


def test_blind_plan_shuffles_all_rows_into_labelled_sheets():
    plan = F.blind_plan(1160, 10)
    assert len(plan) == 1160 and sorted(j for j, _ in plan) == list(range(1160))
    ids = [r for _, r in plan]
    assert len(set(ids)) == 1160 and ids[0] == "S001-01" and ids[9] == "S001-10" and ids[10] == "S002-01" and ids[-1] == "S116-10"
    assert plan == F.blind_plan(1160, 10)  # fixed RNG
    assert [j for j, _ in plan[:10]] != list(range(10))  # shuffled
    assert [r for _, r in F.blind_plan(25, 10)][-1] == "S03-05"


def test_blind_key_maps_rows_without_leaking_into_ids():
    probes = F.load_probes(3)
    rows = [{"config": c, "seed": s, "probe": p, "strokes": None if (c, s) == ("B", 1) else [{}], "reason": ""} for c in "AB" for s in (0, 1) for p in probes]
    plan = F.blind_plan(len(rows), 5)
    key = F.blind_key(rows, plan)
    assert [k["row"] for k in key] == [r for _, r in plan]
    assert {(k["config"], k["seed"], k["probe"]) for k in key} == {(r["config"], r["seed"], r["probe"]["id"]) for r in rows}
    assert all(k["render_fail"] == ((k["config"], k["seed"]) == ("B", 1)) for k in key)
    k0 = key[0]
    assert set(k0) == {"row", "config", "seed", "probe", "latex", "kind", "stratum", "render_fail", "reason"}
    assert all(k["config"] not in k["row"] for k in key)
