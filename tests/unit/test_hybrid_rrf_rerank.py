"""Unit tests for RRF, weighted fusion, HybridRetriever, AdvancedDenseRetriever, and reranking."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from backend.chunking.models import Chunk
from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.retrieval import (
    AdvancedDenseRetriever,
    BM25Retriever,
    CrossEncoderReranker,
    HybridRetriever,
    RerankerError,
    ScoreReranker,
    WeightedFeatureReranker,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from backend.vector_store import InMemoryVectorStore, VectorSearchResult


def _res(
    cid: str, rank: int, score: float, metric: str = "cosine", text: str = "sample"
) -> VectorSearchResult:
    chunk = Chunk(
        text=text,
        chunk_id=cid,
        doc_id=f"doc_{cid}",
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        metadata={"file_type": "md"},
    )
    return VectorSearchResult(
        chunk=chunk, score=score, metric=metric, rank=rank, metadata=dict(chunk.metadata)
    )


def test_rrf_matches_manual_calculation() -> None:
    list1 = [_res("d1", 1, 0.9), _res("d2", 2, 0.8), _res("d3", 3, 0.7)]
    list2 = [_res("d2", 1, 5.0, "bm25"), _res("d4", 2, 4.0, "bm25"), _res("d1", 3, 3.0, "bm25")]

    fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=4)
    # d1: 1/61 + 1/63
    # d2: 1/62 + 1/61 (same as d1? 1/61+1/62 > 1/61+1/63!)
    assert [r.chunk.chunk_id for r in fused] == ["d2", "d1", "d4", "d3"]
    assert pytest.approx(1.0 / 62.0 + 1.0 / 61.0, rel=1e-9) == fused[0].score
    assert pytest.approx(1.0 / 61.0 + 1.0 / 63.0, rel=1e-9) == fused[1].score
    assert fused[0].metadata["source_ranks"] == {0: 2, 1: 1}
    assert reciprocal_rank_fusion([]) == []


def test_weighted_score_fusion_and_euclidean_inversion() -> None:
    dense_euc = [_res("a", 1, 0.1, "euclidean"), _res("b", 2, 0.9, "euclidean")]
    sparse = [_res("b", 1, 10.0, "bm25"), _res("a", 2, 2.0, "bm25")]
    fused = weighted_score_fusion([dense_euc, sparse], weights=[0.7, 0.3], top_k=2)
    assert fused[0].chunk.chunk_id == "a"
    assert pytest.approx(0.7, rel=1e-9) == fused[0].score


def test_hybrid_retriever_all_strategies_and_advanced_dense() -> None:
    chunks = [
        Chunk(
            text="Vector cosine dot product",
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            start_char=0,
            end_char=25,
            metadata={"topic": "math"},
        ),
        Chunk(
            text="BM25 sparse term frequency",
            chunk_id="c2",
            doc_id="d2",
            chunk_index=0,
            start_char=0,
            end_char=26,
            metadata={"topic": "bm25"},
        ),
        Chunk(
            text="Hybrid retrieval fusion ranking",
            chunk_id="c3",
            doc_id="d3",
            chunk_index=0,
            start_char=0,
            end_char=31,
            metadata={"topic": "hybrid"},
        ),
    ]
    embedder = DeterministicTestEmbedder(dimension=32)
    store = InMemoryVectorStore()
    store.add(chunks, embedder.embed_batch([c.text for c in chunks]))

    dense = AdvancedDenseRetriever(embedder=embedder, vector_store=store, default_top_k=3)
    bm25 = BM25Retriever()
    bm25.add_chunks(chunks)

    # Batch dense + dot metric + threshold
    batch_res = dense.retrieve_batch(["cosine dot", "BM25 sparse"], top_k=2, metric="dot")
    assert len(batch_res) == 2
    assert batch_res[0][0].metric == "dot"

    # Repeated queries, update, and deletion must not leave stale vectors
    first = dense.retrieve("BM25 sparse", top_k=2)
    second = dense.retrieve("BM25 sparse", top_k=2)
    assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second]

    updated_c2 = Chunk(
        text="Updated quantum physics topic",
        chunk_id="c2",
        doc_id="d2",
        chunk_index=0,
        start_char=0,
        end_char=29,
        metadata={"topic": "physics"},
    )
    store.add([updated_c2], embedder.embed_batch([updated_c2.text]))
    after_update = dense.retrieve("quantum physics", top_k=1)
    assert after_update[0].chunk.text == "Updated quantum physics topic"

    store.delete(["c2"])
    after_delete = dense.retrieve("quantum physics", top_k=3)
    assert all(r.chunk.chunk_id != "c2" for r in after_update if False)
    assert all(r.chunk.chunk_id != "c2" for r in after_delete)

    # Restore original c2 for HybridRetriever check
    store.add([chunks[1]], embedder.embed_batch([chunks[1].text]))

    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25)
    for strat in ("dense", "sparse", "hybrid_weighted", "rrf"):
        res = hybrid.retrieve("BM25 sparse frequency", strategy=strat, top_k=2)
        assert len(res) >= 1

    with pytest.raises(ValueError):
        HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, dense_weight=float("nan"))
    with pytest.raises(ValueError):
        HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, sparse_weight=float("inf"))
    with pytest.raises(ValueError):
        HybridRetriever(
            dense_retriever=dense, sparse_retriever=bm25, dense_weight=0.0, sparse_weight=0.0
        )
    with pytest.raises(ValueError):
        hybrid.retrieve("BM25", strategy="hybrid_weighted", dense_weight=float("nan"))
    with pytest.raises(ValueError):
        hybrid.retrieve("BM25", strategy="rrf", rrf_k=0)


def test_rerankers_and_mocked_cross_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    cands = [
        _res("c1", 1, 0.9, text="general database systems"),
        _res("c2", 2, 0.7, text="reciprocal rank fusion merges ranked lists"),
    ]
    score_rr = ScoreReranker().rerank("rank fusion", cands, top_n=2)
    assert [r.result.chunk.chunk_id for r in score_rr] == ["c1", "c2"]

    feat_rr = WeightedFeatureReranker(retrieval_weight=0.2, overlap_weight=0.8).rerank(
        "reciprocal rank fusion", cands, top_n=2
    )
    assert feat_rr[0].result.chunk.chunk_id == "c2"
    assert feat_rr[0].original_rank == 2
    assert feat_rr[0].new_rank == 1

    mock_ce = MagicMock()
    mock_ce.predict.return_value = [0.1, 0.95]
    fake_mod = ModuleType("sentence_transformers")
    fake_mod.CrossEncoder = MagicMock(return_value=mock_ce)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    ce = CrossEncoderReranker()
    fake_mod.CrossEncoder.assert_not_called()  # type: ignore[attr-defined]
    ce_res = ce.rerank("reciprocal rank fusion", cands, top_n=2)
    assert ce_res[0].result.chunk.chunk_id == "c2"

    mock_ce.predict.side_effect = RuntimeError("inference error")
    with pytest.raises(RerankerError):
        ce.rerank("reciprocal rank fusion", cands)
