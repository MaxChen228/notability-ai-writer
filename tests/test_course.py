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
