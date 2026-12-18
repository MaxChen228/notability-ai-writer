"""Symbol tables and typographic zone classes shared by the bank, layout statistics and adaptation."""

from matplotlib._mathtext_data import tex2uni

ASCENDERS = set("bdfhklt0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZΩΣΦΨΓΛΔΠΘδβθλ∂∇∀∃†□")

SHORT_ASCENDERS = set("it")

DESCENDERS = set("gjpqyρψηζχξμφγ℘")

FULL_SPAN_DESCENDERS = set("jφψ")

TALL_OPS = set("∫∑∏∬∮")

BRACKETS = set("()[]{}|‖")

MATH_OPS = set("=+-<>≤≥≠±→⇒⇔·*×≈≡∝∈∉⊂⊆∪∩⊥∥~⊗⊕≪≫≻≺⪰⪯∖∴∵≅≃∅∘⋆∧⌣⋮")

PUNCT_LOW = set(".,;:")

PUNCT_HIGH = set("'°")

ROUND_BOTTOM_CHARS = set("aceosuCGOQSU0689")


def classify_symbol(key: str) -> str:
    """Classify any single symbol or multi-char ligature into its typographic zone class."""
    if key in TALL_OPS:
        return "tall_op"
    if key in BRACKETS:
        return "bracket"
    if key in MATH_OPS:
        return "math_op"
    if key in PUNCT_HIGH:
        return "punct_high"
    if key in PUNCT_LOW:
        return "punct_low"
    if len(key) >= 2:
        has_desc = any(c in DESCENDERS for c in key)
        full_asc_set = set("bdfhkl0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        has_full_asc = any(c in full_asc_set for c in key)
        has_short_asc = any(c in SHORT_ASCENDERS for c in key)
        if has_desc and (has_full_asc or has_short_asc):
            return "full_descender"
        if has_desc:
            return "descender"
        if has_full_asc:
            return "ascender"
        if has_short_asc:
            return "short_ascender"
        return "x_height"
    if key in FULL_SPAN_DESCENDERS:
        return "full_descender"
    if key in DESCENDERS:
        return "descender"
    if key in SHORT_ASCENDERS:
        return "short_ascender"
    if key.isdigit():
        return "digit"
    if key.isupper() or key in set("ΩΣΦΨΓΛΔΠΘ∀∃□"):
        return "cap"
    if key in ASCENDERS:
        return "ascender"
    if key == "∞":
        return "x_height"
    return "x_height"


IDEAL_HEIGHT_RATIO = {
    "x_height": 1.00,
    "short_ascender": 1.32,
    "ascender": 1.54,
    "digit": 1.46,
    "cap": 1.56,
    "descender": 1.58,
    "full_descender": 1.88,
    "tall_op": 2.45,
    "bracket": 1.92,
    "math_op": 0.96,
    "punct_low": 0.36,
    "punct_high": 0.42,
}


def tex_char(key: str) -> str:
    """TeX command name -> its Unicode character (\\angle -> ∠, \\% -> %); other keys unchanged."""
    if not key.startswith("\\"):
        return key
    name = key[1:]
    return chr(tex2uni[name]) if name in tex2uni else (name if len(name) == 1 else key)


SYMBOL_NAME_MAP = {
    "minus": "-",
    "plus": "+",
    "equal": "=",
    "comma": ",",
    "period": ".",
    "colon": ":",
    "parenleft": "(",
    "parenright": ")",
    "bracketleft": "[",
    "bracketright": "]",
    "braceleft": "{",
    "braceright": "}",
    "prime": "'",
    "int": "∫",
    "infty": "∞",
    "sum": "∑",
    "Rightarrow": "⇒",
    "rightarrow": "→",
    "cdot": "·",
    "bar": "|",
    "less": "<",
    "greater": ">",
    "leq": "≤",
    "geq": "≥",
    "neq": "≠",
    "pm": "±",
    "uni2112": "ℒ",
    "uniE238": "ℒ",
    "\ue238": "ℒ",
    "uni2212": "-",
    "uni222B": "∫",
    "uni221E": "∞",
    "uni2211": "∑",
    "uni21D2": "⇒",
    "uni2192": "→",
    "uni2032": "'",
    "uni00B7": "·",
    "uni2264": "≤",
    "uni2265": "≥",
    "uni2260": "≠",
    "uni00B1": "±",
    "′": "'",
    "−": "-",
    "∗": "*",
    # Extended STEM Unicode mappings (reuse real personal strokes!)
    "⋅": "·",
    "⟨": "<",
    "⟩": ">",
    "ϵ": "ε",
    "ϕ": "φ",
    "ϑ": "θ",
    "ϖ": "π",
    "ϱ": "ρ",
    "∼": "~",
}
