"""Course retrieval: BM25 alone, hybrid fusion, graceful degradation."""

import fitz
import pytest

from notability_ai.course import CourseIndex, tokens


def _pdf(path, pages):
    d = fitz.open()
    for text in pages:
        d.new_page().insert_text((62, 80), text, fontsize=11)
    d.save(str(path))
    return path


PAGES = ["D latch is transparent while enabled", "A register is a group of D flip-flops", "Karnaugh maps minimise logic"]


def test_bm25_cites_the_page_and_persists(tmp_path):
    idx = CourseIndex(tmp_path / "c")
    assert idx.add([_pdf(tmp_path / "unit9.pdf", PAGES)])["chunks"] == 3
    res = CourseIndex(tmp_path / "c").search("what is a register")
    assert (res["hits"][0]["source"], res["hits"][0]["page"], res["retrieval"]) == ("unit9", 2, ["bm25"])
    assert "nothing" in idx.search("zebra")["note"]
    assert idx.page_png("unit9", 1).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        idx.page_png("unit9", 4)


def test_hybrid_and_fallback(tmp_path):
    def embed(texts, kind):
        return [[1.0, 0.0] if "Karnaugh" in t or kind == "query" else [0.0, 1.0] for t in texts]

    def broken(query, passages):
        raise OSError("offline")

    idx = CourseIndex(tmp_path / "c", embedder=embed, reranker=broken)
    idx.add([_pdf(tmp_path / "u.pdf", PAGES)])
    res = idx.search("卡諾圖")  # no shared words: only meaning finds it
    assert res["hits"][0]["page"] == 3 and res["retrieval"] == ["bm25", "embedding", "rerank failed (OSError)"]
    assert tokens("暫存器") == ["暫存", "存器"]


def test_relevance_gate_rejects_weak_and_partial_matches(tmp_path):
    # a word present on every page carries no evidence: BM25 ~ 0 must not become a "hit"
    pages = [f"notes page{i} topic{i}word content{i}" for i in range(30)]
    idx = CourseIndex(tmp_path / "c")
    idx.add([_pdf(tmp_path / "u.pdf", pages)])
    res = idx.search("notes")
    assert res["hits"] == [] and "nothing" in res["note"]
    assert idx.search("topic7word")["hits"][0]["page"] == 8  # page index is 1-based

    # a short query whose best chunk repeats ONE term must lose to the chunk covering most terms
    pages = ["function " * 20, "integral derivative limit calculus basics"] + [f"filler{i} words{i} here{i}" for i in range(8)]
    idx = CourseIndex(tmp_path / "c2")
    idx.add([_pdf(tmp_path / "v.pdf", pages)])
    res = idx.search("integral derivative limit function")
    assert [h["page"] for h in res["hits"]] == [2] and res["hits"][0]["bm25"] > 0

    # a multi-term query matching only one common corpus word is not evidence either
    pages = ["equations " * 20] + [f"filler{i} words{i} here{i}" for i in range(9)]
    idx = CourseIndex(tmp_path / "c3")
    idx.add([_pdf(tmp_path / "w.pdf", pages)])
    assert idx.search("maxwell equations electromagnetism")["hits"] == []
    assert idx.search("equations")["hits"][0]["page"] == 1  # single-term queries still hit


def test_relevance_gate_dense_paths(tmp_path):
    # 8 chunks on orthogonal axes: a matching query is cosine 1 to one chunk, 1/sqrt(8) to all
    pages = [f"chunk{i} unique{i}text" for i in range(8)]

    def embed(texts, kind):
        out = []
        for t in texts:
            v = [0.0] * 8
            if kind == "query" and "chunk3" in t:
                v[3] = 1.0
            elif kind == "query":
                v = [1.0] * 8  # unrelated to everything: cosine 0.354 < strong gate
            else:
                for i in range(8):
                    if f"chunk{i}" in t:
                        v[i] = 1.0
            out.append(v)
        return out

    idx = CourseIndex(tmp_path / "c", embedder=embed)
    idx.add([_pdf(tmp_path / "u.pdf", pages)])
    hit = idx.search("卡諾方法 chunk3")  # no shared word with chunk3's page beyond the marker
    assert [h["page"] for h in hit["hits"]] == [4] and hit["hits"][0]["cosine"] == 1.0
    miss = idx.search("totally unrelated query")
    assert miss["hits"] == [] and "nothing" in miss["note"]
