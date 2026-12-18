"""Fitted engine tables: production names, loud failure (with the generator command) when one is missing."""

from __future__ import annotations

import json

import numpy as np
import pytest

from notability_ai import paths
from notability_ai.handwriting import engine_knobs, glyph_ratios, hbar_bank, stroke_hooks, wild_bank


def test_production_names():
    assert paths.HOOK_TABLE.name == "hooks.json"
    assert hbar_bank.BANK_PATH == paths.HBAR_BANK and paths.HBAR_BANK.name == "hbar_bank.json"
    assert wild_bank.WILD_CARD == paths.WILD_CARD and engine_knobs.DEFAULT.wild_card == paths.WILD_CARD.name
    assert paths.GLYPH_RATIOS.name == "glyph_ratios.json"


def test_missing_hook_table_names_generator(monkeypatch, tmp_path):
    monkeypatch.setattr(stroke_hooks, "HOOK_TABLE", tmp_path / "nope.json")
    with pytest.raises(FileNotFoundError, match="python -m notability_ai.handwriting.stroke_hooks"):
        stroke_hooks.table()


def test_missing_hbar_bank_names_generator(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m notability_ai.handwriting.hbar_bank"):
        hbar_bank.load(str(tmp_path / "nope.json"))


def test_missing_wild_card_names_generator(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m notability_ai.handwriting.wild_bank build"):
        wild_bank.load_symbols(tmp_path / "nope.json")


def test_missing_ratio_table_names_generator(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m notability_ai.handwriting.glyph_ratios"):
        glyph_ratios.load(str(tmp_path / "nope.json"))


def test_hook_fit_tables_real_deficit(tmp_path):
    """fit() on synthetic lines: real ends that turn back get hooks; the add-probability is the turn-rate deficit."""
    rng = np.random.default_rng(0)

    def stroke(hooked: bool) -> np.ndarray:
        q = np.stack([np.linspace(0, 20, 12), rng.normal(0, 0.05, 12) + np.linspace(0, 2, 12)], axis=1)
        if hooked:
            q[0] = q[2] + np.array([1.5, -1.0])  # the pen lands past the body and doubles back
        return q

    lines = [(2.0, [stroke(i % 2 == 0) for i in range(6)], [stroke(False) for _ in range(6)]) for _ in range(20)]
    out = tmp_path / "hooks.json"
    tb = stroke_hooks.fit(out, lines=lines)
    cell = tb["cells"]["start"]["flat:0"]
    assert cell["r_real"] == pytest.approx(0.5) and cell["r_eng"] == 0.0 and cell["p"] == pytest.approx(0.5)
    assert len(cell["hooks"]) == 60 and json.loads(out.read_text())["cells"]["start"]["flat:0"]["p"] == cell["p"]
    with pytest.raises(FileExistsError):
        stroke_hooks.fit(out, lines=lines)
