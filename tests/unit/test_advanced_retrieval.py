"""Unit tests for Phase 3 Advanced Retrieval Engine."""

from __future__ import annotations

from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.ingestion.models import Document, DocumentMetadata
from backend.intelligence import QueryAnalyzer
from backend.retrieval import AdvancedDenseRetriever, BM25Retriever, HybridRetriever
from backend.retrieval.advanced import (
    AdaptiveRetriever,
    MultiQueryRetriever,
    ParentChildRetriever,
    SentenceWindowRetriever,
)
from backend.vector_store import InMemoryVectorStore


def _make_doc(name: str, text: str) -> Document:
    return Document(
        text=text,
        metadata=DocumentMetadata(
            filename=name,
            source_path=f"/tmp/{name}",
            file_type="txt",
            file_size_bytes=len(text),
        ),
    )


def test_parent_child_and_sentence_window_retrieval() -> None:
    doc = _make_doc(
        "rag.txt",
        "First sentence introduces RAG. "
        "Second sentence explains BM25 sparse term frequency scoring in detail. "
        "Third sentence describes Reciprocal Rank Fusion across ranked lists. "
        "Fourth sentence summarizes context compression and MMR.",
    )
    embedder = DeterministicTestEmbedder(dimension=32)

    pc = ParentChildRetriever(embedder=embedder)
    p_cnt, c_cnt = pc.index_documents([doc])
    assert p_cnt >= 1 and c_cnt >= 1
    pc_res = pc.retrieve("BM25 sparse term frequency", top_k=2)
    assert len(pc_res) >= 1
    assert pc_res[0].metadata["expansion_method"] == "parent_child"
    assert "matched_child_id" in pc_res[0].metadata

    sw = SentenceWindowRetriever(embedder=embedder, window_size=1)
    s_cnt = sw.index_documents([doc])
    assert s_cnt == 4
    sw_res = sw.retrieve("BM25 sparse term frequency", top_k=1)
    assert len(sw_res) == 1
    assert sw_res[0].metadata["expansion_method"] == "sentence_window"
    assert "First sentence" in sw_res[0].chunk.text
    assert "Third sentence" in sw_res[0].chunk.text


def test_multi_query_and_adaptive_retrieval() -> None:
    doc = _make_doc(
        "notes.txt",
        "Reciprocal Rank Fusion combines dense and sparse rankings. "
        "Maximal Marginal Relevance balances relevance and diversity.",
    )
    embedder = DeterministicTestEmbedder(dimension=32)
    store = InMemoryVectorStore()
    pc = ParentChildRetriever(embedder=embedder)
    parents = pc.parent_chunker.chunk_documents([doc])
    store.add(parents, embedder.embed_batch([c.text for c in parents]))
    bm25 = BM25Retriever()
    bm25.add_chunks(parents)

    hybrid = HybridRetriever(
        dense_retriever=AdvancedDenseRetriever(embedder=embedder, vector_store=store),
        sparse_retriever=bm25,
    )
    mq = MultiQueryRetriever(hybrid, max_queries=3)
    mq_res = mq.retrieve(
        ["Reciprocal Rank Fusion", "RRF dense sparse", "Reciprocal Rank Fusion"],
        top_k=2,
    )
    assert len(mq_res) >= 1
    assert mq_res[0].metadata["multi_query_count"] == 2

    analyzer = QueryAnalyzer()
    adaptive = AdaptiveRetriever(hybrid, base_top_k=2, max_top_k=6)
    analysis = analyzer.analyze("Explain Reciprocal Rank Fusion and then compare it with MMR")
    ad_res = adaptive.retrieve(analysis.normalized_query, analysis=analysis)
    assert len(ad_res) >= 1
    assert "adaptive_top_k" in ad_res[0].metadata
