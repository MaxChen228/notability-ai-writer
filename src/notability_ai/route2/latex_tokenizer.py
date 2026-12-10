"""
latex_tokenizer.py — Semantic LaTeX + ASCII tokenizer (CURRENT text frontend for flow_dit_v2 and mono_ink).

Treats LaTeX commands (`\\frac`, `\\int`, `\\infty`, `\\lim`, `\\to`, `\\alpha`, ...) as single
atomic tokens instead of splitting them into ASCII letters, strips purely visual spacing macros
(`\\left`, `\\right`, `\\quad`, `\\,`, `\\;`), and filters out CJK lines.
"""

import re
from collections import Counter

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
TOK_RE = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z\s]|\S| ")
STRIP_CMDS = {
    r"\left",
    r"\right",
    r"\big",
    r"\Big",
    r"\bigg",
    r"\Bigg",
    r"\quad",
    r"\qquad",
    r"\,",
    r"\;",
    r"\!",
    r"\:",
    r"\ ",
    r"\text",
    r"\mathrm",
    r"\mathbf",
    r"\mathcal",
    r"\mathbb",
    r"\displaystyle",
}

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


def is_en_math(text: str) -> bool:
    return bool(text) and not CJK_RE.search(text)


def tokenize_latex(text: str) -> list[str]:
    out = []
    for tok in TOK_RE.findall(text):
        if tok in STRIP_CMDS:
            continue
        if tok == " ":
            if out and out[-1] != " ":
                out.append(" ")
            continue
        out.append(tok)
    while out and out[-1] == " ":
        out.pop()
    return out


class LatexTokenizer:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def build(cls, texts: list[str], min_count: int = 3) -> "LatexTokenizer":
        c = Counter()
        for t in texts:
            c.update(tokenize_latex(t))
        vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(k for k, v in c.items() if v >= min_count)
        return cls(vocab)

    def encode(self, text: str, max_len: int = 160) -> list[int]:
        toks = tokenize_latex(text)[: max_len - 2]
        return [BOS_ID] + [self.stoi.get(t, UNK_ID) for t in toks] + [EOS_ID]

    def to_json(self) -> list[str]:
        return self.itos

    @classmethod
    def from_json(cls, itos: list[str]) -> "LatexTokenizer":
        return cls(itos)
