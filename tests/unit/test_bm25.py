"""Unit tests for BM25 sparse retrieval from scratch."""

from __future__ import annotations

import math

import pytest

from backend.chunking.models import Chunk
from backend.retrieval.bm25 import BM25Retriever, SimpleTokenizer


def _chunk(cid: str, text: str, category: str = "general") -> Chunk:
    return Chunk(
        text=text,
        chunk_id=cid,
        doc_id=f"doc_{cid}",
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        metadata={"category": category},
    )


def test_bm25_matches_manual_calculation() -> None:
    # Toy corpus:
    # d1: "apple banana" (len=2)
    # d2: "apple apple orange" (len=3)
    # d3: "banana orange grape" (len=3)
    # N = 3, avgdl = 8 / 3
    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.add_chunks(
        [
            _chunk("d1", "apple banana"),
            _chunk("d2", "apple apple orange"),
            _chunk("d3", "banana orange grape"),
        ]
    )

    assert bm25.corpus_size == 3
    assert pytest.approx(8.0 / 3.0) == bm25.avg_doc_length
    assert bm25.document_frequency("apple") == 2

    # Manual IDF("apple") = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1 + 1.5 / 2.5) = ln(1.6)
    expected_idf = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))
    assert pytest.approx(expected_idf, rel=1e-9) == bm25.idf("apple")

    # Manual score(d2, ["apple"]): tf=2, |d2|=3, avgdl=8/3
    norm_d2 = 1.0 - 0.75 + 0.75 * (3.0 / (8.0 / 3.0))
    expected_score_d2 = expected_idf * (2.0 * 2.5) / (2.0 + 1.5 * norm_d2)
    assert pytest.approx(expected_score_d2, rel=1e-9) == bm25.score_document("d2", ["apple"])

    results = bm25.retrieve("apple", top_k=2)
    assert [r.chunk.chunk_id for r in results] == ["d2", "d1"]
    assert pytest.approx(expected_score_d2, rel=1e-9) == results[0].score


def test_bm25_edge_cases_delete_and_filter() -> None:
    bm25 = BM25Retriever(tokenizer=SimpleTokenizer(stopwords=frozenset({"the", "is"})))
    assert bm25.retrieve("anything") == []

    bm25.add_chunks(
        [
            _chunk("c1", "The BM25 algorithm is fast", category="ir"),
            _chunk("c2", "BM25 ranking uses term frequency", category="ml"),
        ]
    )
    assert bm25.retrieve("") == []
    assert bm25.retrieve("unknowntermxyz") == []

    filtered = bm25.retrieve("BM25", top_k=5, metadata_filter={"category": "ml"})
    assert [r.chunk.chunk_id for r in filtered] == ["c2"]

    assert bm25.delete_chunks(["c1", "missing"]) == 1
    assert bm25.corpus_size == 1
    assert bm25.document_frequency("fast") == 0

    bm25.clear()
    assert bm25.corpus_size == 0
    assert bm25.avg_doc_length == 0.0
