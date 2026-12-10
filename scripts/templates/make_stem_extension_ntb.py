#!/usr/bin/env python3
"""
make_stem_extension_ntb.py — Generate a compact 2-page STEM Extension Template (30 symbols x 10 copies).

Adds the 15 remaining STEM Greek letters (ρ ψ η τ ν κ ξ ζ χ Ω Σ Φ Ψ Γ Λ) and 15 STEM
math/physics/logic/set operators (× ≈ ≡ ∝ ∈ ∉ ⊂ ∪ ∩ ∀ ∃ ⊥ ∥ ° ~) on 2 spacious pages
with the exact same 4-line Example guide column! Filling takes ~4 minutes and merges directly
into `data/penmark_card/personal_card.json` via `ingest_template_ntb.py --spec data/penmark_card/extension_spec.json`.
"""

import argparse

import make_template_ntb as mt

from notability_ai.paths import OUTPUTS, PENMARK

EXT_SYMBOLS = [
    # 15 remaining Greek letters for Physics / EE / Quantum / ML / Stats
    "ρ",
    "ψ",
    "η",
    "τ",
    "ν",
    "κ",
    "ξ",
    "ζ",
    "χ",
    "Ω",
    "Σ",
    "Φ",
    "Ψ",
    "Γ",
    "Λ",
    # 15 remaining STEM math / set / logic / vector operators
    "×",
    "≈",
    "≡",
    "∝",
    "∈",
    "∉",
    "⊂",
    "∪",
    "∩",
    "∀",
    "∃",
    "⊥",
    "∥",
    "°",
    "~",
]

EXT_SUBLABELS = {
    "ρ": "rho",
    "ψ": "psi",
    "η": "eta",
    "τ": "tau",
    "ν": "nu",
    "κ": "kappa",
    "ξ": "xi",
    "ζ": "zeta",
    "χ": "chi",
    "Ω": "Omega",
    "Σ": "Sigma",
    "Φ": "Phi",
    "Ψ": "Psi",
    "Γ": "Gamma",
    "Λ": "Lambda",
    "×": "times",
    "≈": "approx",
    "≡": "equiv",
    "∝": "propto",
    "∈": "in",
    "∉": "notin",
    "⊂": "subset",
    "∪": "cup",
    "∩": "cap",
    "∀": "forall",
    "∃": "exists",
    "⊥": "perp",
    "∥": "parallel",
    "°": "deg",
    "~": "sim",
}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()  # --help must not regenerate the templates/specs
    mt.SYMBOLS_ORDERED = EXT_SYMBOLS
    mt.SYMBOL_SUBLABELS.update(EXT_SUBLABELS)
    out_pdf = OUTPUTS / "STEM_Extension_Template_10x.pdf"
    out_ntb = OUTPUTS / "STEM_Extension_Template_10x.ntb"
    out_spec = PENMARK / "extension_spec.json"
    mt.build_template(out_pdf, out_ntb, out_spec, copies=10)


if __name__ == "__main__":
    main()
