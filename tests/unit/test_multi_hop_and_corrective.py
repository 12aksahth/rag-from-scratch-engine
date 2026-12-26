"""Unit tests for Phase 3 Multi-Hop Retrieval and Corrective RAG."""

from __future__ import annotations

import pytest

from backend.chunking.models import Chunk
from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.intelligence import QueryAnalyzer, QueryDecomposer
from backend.intelligence.models import DecompositionResult, SubQuestion
from backend.orchestration import (
    AnswerabilityStatus,
    CorrectiveRAGController,
    MultiHopRetriever,
    RetrievalQualityEvaluator,
)
from backend.retrieval import AdvancedDenseRetriever, BM25Retriever, HybridRetriever
from backend.vector_store import InMemoryVectorStore


def test_multi_hop_bounded_execution_and_cycle_guard() -> None:
    chunks = [
        Chunk(
            text="BM25 ranks documents using TF and IDF.",
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            start_char=0,
            end_char=38,
        ),
        Chunk(
            text="RRF combines ranked lists via 1/(k+rank).",
            chunk_id="c2",
            doc_id="d2",
            chunk_index=0,
            start_char=0,
            end_char=41,
        ),
    ]
    embedder = DeterministicTestEmbedder(dimension=32)
    store = InMemoryVectorStore()
    store.add(chunks, embedder.embed_batch([c.text for c in chunks]))
    bm25 = BM25Retriever()
    bm25.add_chunks(chunks)
    hybrid = HybridRetriever(
        dense_retriever=AdvancedDenseRetriever(embedder=embedder, vector_store=store),
        sparse_retriever=bm25,
    )

    mh = MultiHopRetriever(hybrid, decomposer=QueryDecomposer(), max_hops=2, max_attempts=2)
    res = mh.retrieve("What is BM25 and then how does RRF combine lists?")
    assert res.completed_all_hops is True
    assert len(res.hops) == 2
    assert len(res.merged_results) >= 1

    # Cycle detection stops safely
    cyclic = DecompositionResult(
        original_query="cyclic",
        is_decomposed=True,
        subquestions=[
            SubQuestion("sub_1", "q1", depends_on=("sub_2",), order=0),
            SubQuestion("sub_2", "q2", depends_on=("sub_1",), order=1),
        ],
        cycle_detected=True,
    )
    cyc_res = mh.retrieve("cyclic", decomposition=cyclic)
    assert cyc_res.completed_all_hops is False
    assert cyc_res.stopped_reason == "cycle_detected_in_decomposition"


def test_corrective_rag_retries_and_abstention() -> None:
    analyzer = QueryAnalyzer()
    analysis = analyzer.analyze("Explain quantum entanglement telemetry")
    evaluator = RetrievalQualityEvaluator(min_coverage_threshold=0.5, min_results=1)
    controller = CorrectiveRAGController(evaluator=evaluator, max_retries=2)

    # Empty initial results -> triggers bounded retries -> still insufficient
    final_res, assessment, actions = controller.run_with_correction(
        query="Explain quantum entanglement telemetry",
        analysis=analysis,
        initial_results=[],
        fallback_strategy="sparse",
        retrieve_fn=lambda _q, _s: [],
    )
    assert final_res == []
    assert assessment.answerability == AnswerabilityStatus.INSUFFICIENT_EVIDENCE
    assert len(actions) == 2

    with pytest.raises(ValueError):
        RetrievalQualityEvaluator(min_coverage_threshold=1.5)
