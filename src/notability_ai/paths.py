"""Single source of truth for repository paths and machine-level settings.

Everything personal (data/, models/, outputs/) is gitignored and lives under the repo root.
Import constants from here instead of re-deriving ``Path(__file__).parents[...]``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
ROUTE2_SEQ = DATA / "route2_seq"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SCRIPTS = ROOT / "scripts"
EVALS = ROOT / "evals"
THIRD_PARTY = ROOT / "third_party"
DIFFINK = THIRD_PARTY / "DiffInk"

PENMARK = DATA / "penmark_card"
CARD = PENMARK / "personal_card.json"
CARD_SHEET = PENMARK / "personal_card_sheet.png"
# Fitted engine tables (harvest-split real ink; never opt/audit). Generators: see the loader of each.
HOOK_TABLE = PENMARK / "hooks.json"  # pen-landing hooks / end flicks: python -m notability_ai.handwriting.stroke_hooks
HBAR_BANK = PENMARK / "hbar_bank.json"  # hand-drawn bar residuals: python -m notability_ai.handwriting.hbar_bank
WILD_CARD = PENMARK / "wild_card.json"  # in-context wild glyph variants: python -m notability_ai.handwriting.wild_bank build
GLYPH_RATIOS = PENMARK / "glyph_ratios.json"  # in-context letter height ratios: python -m notability_ai.handwriting.glyph_ratios <out>
# variant confusability readers (cache of personal_card.json + wild_card.json): python -m notability_ai.handwriting.variant_filter build
VARIANT_FILTER = PENMARK / "variant_filter.npz"
LAYOUT_FIT = DATA / "layout_fit"
LAYOUT_BANK = LAYOUT_FIT / "layout_bank.json"
STUDIO_DATA = DATA / "studio"
AGENT_DATA = DATA / "agent"
FIXTURES = DATA / "fixtures"

PY = str(ROOT / ".venv" / "bin" / "python")

# Notability: the master template note (card-sync source) and the default import folder.
MASTER_NOTE = "4c12ba7a-4427-422b-911c-75fd00df9805"
DEFAULT_FOLDER = "Handwriting AI"


def notability_bin() -> str | None:
    """Path to the `notability` CLI (Zpankz/notability-cli), or None if not installed."""
    exe = shutil.which("notability") or str(Path.home() / ".cargo" / "bin" / "notability")
    return exe if Path(exe).exists() else None
