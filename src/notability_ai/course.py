"""Course-material retrieval (RAG) over the lecture slides the user studies from.

One slide page is one chunk, carrying its unit heading (a chunk that knows where it came from). Retrieval is
hybrid: BM25 (offline, exact terms) and, when an NVIDIA key is present, embeddings (meaning, cross-lingual)
fused by reciprocal rank, then a reranker on the short list. Without a key or network it degrades to BM25 and
says so. Every hit carries its file and page, so an answer can cite it and the page itself can be looked at.

The PDFs and the index are personal/course data: data/course/ (gitignored).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fitz

from notability_ai.agent.llm import PROVIDERS, SECRETS, _read_env_file
from notability_ai.paths import DATA

COURSE_DIR = DATA / "course"
EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b"
RERANK_URL = f"https://ai.api.nvidia.com/v1/retrieval/{RERANK_MODEL}/reranking"

# Relevance gate (search must be able to say "nothing matches", not return the least-irrelevant page):
# a hit counts via strong keyword evidence (BM25 above a corpus-size-scaled floor and within 0.35x of the
# top BM25 score), a strong embedding cosine, or moderate amounts of both. BM25 scales with log(corpus),
# so the absolute floor is calibrated at a 192-chunk course and scaled by log(1+N) for smaller ones.
_BM25_FLOOR = 2.0
_BM25_FLOOR_REF = 192
_BM25_RELATIVE = 0.35
_COSINE_STRONG = 0.45
_COSINE_MODERATE = 0.35
_SHORT_QUERY_TERMS = 8  # at/below this many distinct query terms, a hit must also cover half of them
_SHORT_QUERY_COVERAGE = 0.5

Embedder = Callable[[list[str], str], list[list[float]]]  # (texts, "query" | "passage") -> vectors
Reranker = Callable[[str, list[str]], list[int]]  # (query, passages) -> passage indices, best first

_WORD = re.compile(r"[a-z0-9]+|[一-鿿]+")
_STOP = frozenset("a an the of to in is are and or for on with by as at be it this that what how why does do".split())


def tokens(text: str) -> list[str]:
    """Lower-case words; CJK runs become character bigrams (there are no spaces to split on)."""
    out: list[str] = []
    for w in _WORD.findall(text.lower()):
        if "一" <= w[0] <= "鿿":
            out += [w[i : i + 2] for i in range(max(1, len(w) - 1))]
        elif w not in _STOP:
            out.append(w)
    return out


def _pages(pdf: Path) -> list[dict[str, Any]]:
    with fitz.open(pdf) as doc:
        raw = [[ln.strip() for ln in page.get_text().splitlines() if ln.strip()] for page in doc]
    # lines repeated on the cover and the outline pages (course name, lecturer, date) say nothing about a slide
    common = {ln for ln, n in Counter(ln for lines in raw for ln in set(lines)).items() if n > max(3, len(raw) // 2)}
    unit = next((ln for lines in raw for ln in lines if ln.startswith("§")), pdf.stem)
    chunks = []
    for i, lines in enumerate(raw, 1):
        body = [ln for ln in lines if ln not in common and not ln.isdigit()]
        if body:
            chunks.append({"source": pdf.stem, "page": i, "unit": unit, "title": body[0][:80], "text": "\n".join(body)})
    return chunks


def _nvidia_key() -> str | None:
    env = {**_read_env_file(SECRETS / PROVIDERS["nvidia"].secrets_file), **os.environ}
    return env.get(PROVIDERS["nvidia"].key_env)


def nvidia_embedder() -> Embedder | None:
    key = _nvidia_key()
    if not key:
        return None
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=PROVIDERS["nvidia"].base_url, timeout=60.0, max_retries=2)

    def embed(texts: list[str], kind: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            r = client.embeddings.create(
                model=EMBED_MODEL, input=texts[i : i + 32], encoding_format="float", extra_body={"input_type": kind, "truncate": "END"}
            )
            out += [d.embedding for d in r.data]
        return out

    return embed


def nvidia_reranker() -> Reranker | None:
    key = _nvidia_key()
    if not key:
        return None

    def rerank(query: str, passages: list[str]) -> list[int]:
        body = {"model": RERANK_MODEL, "query": {"text": query}, "passages": [{"text": p[:4000]} for p in passages]}
        req = urllib.request.Request(
            RERANK_URL, json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return [x["index"] for x in json.load(r)["rankings"]]

    return rerank


class CourseIndex:
    def __init__(self, root: Path = COURSE_DIR, embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.root = Path(root)
        self.embedder, self.reranker = embedder, reranker
        self.chunks: list[dict[str, Any]] = []
        p = self.root / "index.json"
        if p.exists():
            self.chunks = json.loads(p.read_text(encoding="utf-8"))["chunks"]

    def add(self, pdfs: list[Path]) -> dict[str, Any]:
        """Copy the PDFs into the course folder and (re)index them; other indexed files are kept."""
        self.root.mkdir(parents=True, exist_ok=True)
        for pdf in pdfs:
            dst = self.root / Path(pdf).name
            if Path(pdf).resolve() != dst.resolve():
                shutil.copy(pdf, dst)
            fresh = _pages(dst)
            self.chunks = [c for c in self.chunks if c["source"] != dst.stem] + fresh
        if self.embedder:
            todo = [c for c in self.chunks if "vector" not in c]
            vectors = self.embedder([f"{c['unit']} — {c['title']}\n{c['text']}" for c in todo], "passage") if todo else []
            for c, v in zip(todo, vectors):
                c["vector"] = [round(x, 6) for x in v]
        (self.root / "index.json").write_text(json.dumps({"chunks": self.chunks}, ensure_ascii=False), encoding="utf-8")
        return {"chunks": len(self.chunks), "sources": sorted({c["source"] for c in self.chunks}), "embedded": sum("vector" in c for c in self.chunks)}

    def _doc_tokens(self) -> list[set[str]]:
        return [set(tokens(f"{c['unit']} {c['title']} {c['title']} {c['text']}")) for c in self.chunks]

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        docs = [Counter(tokens(f"{c['unit']} {c['title']} {c['title']} {c['text']}")) for c in self.chunks]
        avg = sum(sum(d.values()) for d in docs) / max(1, len(docs))
        scores = [0.0] * len(docs)
        for term in set(tokens(query)):
            df = sum(term in d for d in docs)
            if not df:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            for i, d in enumerate(docs):
                if term in d:
                    scores[i] += idf * d[term] * (k1 + 1) / (d[term] + k1 * (1 - b + b * sum(d.values()) / avg))
        return {i: s for i, s in enumerate(scores) if s > 0}

    def _bm25(self, query: str) -> list[int]:
        scores = self._bm25_scores(query)
        return sorted(scores, key=lambda i: -scores[i])

    def _dense_scores(self, query: str) -> dict[int, float]:
        q = self.embedder([query], "query")[0]
        norm = math.hypot(*q) or 1.0
        return {i: sum(x * y for x, y in zip(q, c["vector"])) / (norm * (math.hypot(*c["vector"]) or 1.0)) for i, c in enumerate(self.chunks) if "vector" in c}

    def _dense(self, query: str) -> list[int]:
        sims = self._dense_scores(query)
        return sorted(sims, key=lambda i: -sims[i])

    def _relevant(self, i: int, bm25: dict[int, float], dense: dict[int, float], doc_tokens: list[set[str]], qterms: set[str]) -> bool:
        b, c = bm25.get(i, 0.0), dense.get(i)
        top_b = max(bm25.values(), default=0.0)
        floor = _BM25_FLOOR * math.log(1 + len(self.chunks)) / math.log(1 + _BM25_FLOOR_REF)
        keyword = b >= floor and b >= _BM25_RELATIVE * top_b
        semantic = c is not None and c >= _COSINE_STRONG
        moderate = b >= floor / 2 and b >= _BM25_RELATIVE * top_b and c is not None and c >= _COSINE_MODERATE
        if not (keyword or semantic or moderate):
            return False
        if len(qterms) <= _SHORT_QUERY_TERMS and not semantic:  # a semantic hit may share no words (cross-lingual)
            denom = {t for t in qterms if any(t in d for d in doc_tokens)}
            if denom and len(qterms & doc_tokens[i]) / len(denom) < _SHORT_QUERY_COVERAGE:
                return False
            if len(qterms) >= 3 and len(denom) == 1 and not moderate:
                return False  # multi-term query matched a single (often generic) corpus word: no evidence
        return True

    def search(self, query: str, k: int = 4) -> dict[str, Any]:
        if not self.chunks:
            raise RuntimeError("no course material indexed (run: nbw course-add <pdf>...)")
        bm25 = self._bm25_scores(query)
        rankings, used = [sorted(bm25, key=lambda i: -bm25[i])[:20]], ["bm25"]
        dense: dict[int, float] = {}
        if self.embedder and any("vector" in c for c in self.chunks):
            try:
                dense = self._dense_scores(query)
                rankings.append(sorted(dense, key=lambda i: -dense[i])[:20])
                used.append("embedding")
            except Exception as e:  # offline / quota: keyword search still answers
                used.append(f"embedding failed ({type(e).__name__})")
        fused: Counter = Counter()
        for r in rankings:  # reciprocal rank fusion
            for rank, i in enumerate(r):
                fused[i] += 1.0 / (60 + rank)
        order = [i for i, _ in fused.most_common(12)]
        if self.reranker and len(order) > 1:
            try:
                order = [order[j] for j in self.reranker(query, [self.chunks[i]["text"] for i in order])]
                used.append("rerank")
            except Exception as e:
                used.append(f"rerank failed ({type(e).__name__})")
        qterms = set(tokens(query))
        doc_tokens = self._doc_tokens() if len(qterms) <= _SHORT_QUERY_TERMS else []
        order = [i for i in order if self._relevant(i, bm25, dense, doc_tokens, qterms)]
        hits = []
        for i in order[:k]:
            hit = {key: self.chunks[i][key] for key in ("source", "page", "unit", "title")}
            hit["text"] = self.chunks[i]["text"][:1200]
            hit["bm25"] = round(bm25.get(i, 0.0), 3)
            if dense:
                hit["cosine"] = round(dense.get(i, 0.0), 3)
            hits.append(hit)
        out: dict[str, Any] = {"retrieval": used, "hits": hits}
        if not hits:
            out["note"] = "nothing in the course material matches; say so instead of guessing"
        return out

    def page_png(self, source: str, page: int, dpi: int = 110) -> bytes:
        path = self.root / f"{Path(source).name}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"no course file {source!r}; indexed: {sorted({c['source'] for c in self.chunks})}")
        with fitz.open(path) as doc:
            if not 1 <= page <= len(doc):
                raise ValueError(f"page {page} out of range (1..{len(doc)})")
            return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


def default_index() -> CourseIndex:
    return CourseIndex(embedder=nvidia_embedder(), reranker=nvidia_reranker())
