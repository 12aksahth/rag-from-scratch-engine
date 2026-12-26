"""Reproducible Phase 3 baseline, ablation, and latency/memory benchmark runner."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.chunking import FixedSizeChunker
from backend.context import ContextPacker
from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.evaluation import (
    RetrievalEvaluator,
    classification_accuracy,
    context_recall,
)
from backend.generation.deterministic import DeterministicDevGenerator
from backend.intelligence import QueryAnalyzer, QueryIntent, QueryRouter
from backend.knowledge_graph import KnowledgeGraph
from backend.orchestration import AdvancedRAGPipeline
from backend.retrieval import (
    AdvancedDenseRetriever,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
)
from backend.retrieval.advanced import AdaptiveRetriever
from backend.vector_store import InMemoryVectorStore
from benchmarks.dataset import build_benchmark_dataset


@dataclass(frozen=True)
class Phase3StrategyReport:
    """Measured quality, latency, and memory for one baseline or Phase 3 strategy."""

    strategy: str
    mean_latency_ms: float
    p95_latency_ms: float
    peak_memory_kb: float
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    context_recall_score: float = 0.0
    notes: str = ""


@dataclass(frozen=True)
class Phase3BenchmarkReport:
    """Complete Phase 3 comparison and ablation report."""

    dataset_size: int
    top_k: int
    intent_accuracy: float
    routing_accuracy: float
    strategies: list[Phase3StrategyReport] = field(default_factory=list)
    failure_cases: list[str] = field(default_factory=list)


def run_phase3_benchmarks(*, top_k: int = 5, num_distractors: int = 200) -> Phase3BenchmarkReport:
    """Compare Phase 1, Phase 2, and Phase 3 retrieval & intelligence configurations."""
    ds = build_benchmark_dataset(num_distractors=num_distractors)
    embedder = DeterministicTestEmbedder(dimension=64, normalize=True)
    evaluator = RetrievalEvaluator()

    # Build Phase 1/2 stores
    store = InMemoryVectorStore()
    embs = embedder.embed_batch([c.text for c in ds.chunks])
    store.add(ds.chunks, embs)

    bm25 = BM25Retriever()
    bm25.add_chunks(ds.chunks)

    p1_dense = DenseRetriever(embedder=embedder, vector_store=store, default_top_k=top_k)
    p2_dense = AdvancedDenseRetriever(embedder=embedder, vector_store=store, default_top_k=top_k)
    p2_hybrid = HybridRetriever(
        dense_retriever=p2_dense, sparse_retriever=bm25, default_top_k=top_k
    )
    p3_adaptive = AdaptiveRetriever(p2_hybrid, base_top_k=top_k)
    p3_packer = ContextPacker(max_tokens=400, mmr_lambda=0.7)

    kg = KnowledgeGraph()
    kg.index_chunks(ds.chunks)

    adv_pipeline = AdvancedRAGPipeline(
        embedder=embedder,
        chunker=FixedSizeChunker(chunk_size=1000, chunk_overlap=0),
        generator=DeterministicDevGenerator(),
        default_top_k=top_k,
    )
    adv_pipeline.ingest_chunks(ds.chunks)

    # Query intelligence accuracy check on labeled synthetic queries
    analyzer = QueryAnalyzer()
    router = QueryRouter()
    labeled_queries = [
        ("What is BM25?", QueryIntent.FACTUAL, "rrf"),
        ("Compare BM25 and Cosine similarity", QueryIntent.COMPARISON, "graph"),
        ("How to configure PersistentVectorStore?", QueryIntent.PROCEDURAL, "rrf"),
        ("What is BM25 and then how does RRF use it?", QueryIntent.MULTI_HOP, "multi_hop"),
    ]
    pred_intents = [analyzer.analyze(q).intent for q, _, _ in labeled_queries]
    exp_intents = [i for _, i, _ in labeled_queries]
    pred_routes = [
        router.route(analyzer.analyze(q)).selected_strategy for q, _, _ in labeled_queries
    ]
    exp_routes = [r for _, _, r in labeled_queries]

    strategy_reports: list[Phase3StrategyReport] = []
    failure_cases: list[str] = []

    def _bench(name: str, fn: Any, notes: str) -> Phase3StrategyReport:
        lats: list[float] = []
        retrieved_map: dict[str, list[str]] = {}
        ctx_recalls: list[float] = []

        tracemalloc.start()
        for j in ds.judgments:
            t0 = time.perf_counter()
            ids, texts = fn(j.query)
            lats.append((time.perf_counter() - t0) * 1000.0)
            retrieved_map[j.query_id] = ids
            ctx_recalls.append(context_recall(texts, set(analyzer.analyze(j.query).keywords)))
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rep = evaluator.evaluate(ds.judgments, retrieved_map, k=top_k)
        for q_res in rep.per_query:
            if q_res.recall_at_k == 0.0:
                failure_cases.append(f"{name}:{q_res.query_id}:zero_recall")

        return Phase3StrategyReport(
            strategy=name,
            mean_latency_ms=float(np.mean(lats)),
            p95_latency_ms=float(np.percentile(lats, 95)),
            peak_memory_kb=peak_bytes / 1024.0,
            recall_at_k=rep.mean_recall_at_k,
            precision_at_k=rep.mean_precision_at_k,
            mrr=rep.mrr,
            ndcg_at_k=rep.mean_ndcg_at_k,
            context_recall_score=float(np.mean(ctx_recalls)),
            notes=notes,
        )

    def _ids_and_texts(res: list[Any]) -> tuple[list[str], list[str]]:
        return [r.chunk.chunk_id for r in res], [r.chunk.text for r in res]

    def _run_contextual(q: str) -> tuple[list[str], list[str]]:
        cands = p2_hybrid.retrieve(q, strategy="rrf", top_k=top_k * 2)
        pkg = p3_packer.pack(q, cands, top_k=top_k)
        return [r.chunk.chunk_id for r in pkg.selected_results], [
            r.chunk.text for r in pkg.selected_results
        ]

    def _run_pipeline(q: str) -> tuple[list[str], list[str]]:
        resp = adv_pipeline.query(q, top_k=top_k)
        return [s.chunk_id for s in resp.sources], [
            r.chunk.text for r in resp.context_package.selected_results
        ]

    strategy_reports.append(
        _bench(
            "phase1_dense",
            lambda q: _ids_and_texts(p1_dense.retrieve(q, top_k=top_k)),
            "Phase 1 DenseRetriever baseline",
        )
    )
    strategy_reports.append(
        _bench(
            "phase2_dense",
            lambda q: _ids_and_texts(p2_dense.retrieve(q, top_k=top_k)),
            "Phase 2 AdvancedDenseRetriever",
        )
    )
    strategy_reports.append(
        _bench(
            "phase2_bm25",
            lambda q: _ids_and_texts(bm25.retrieve(q, top_k=top_k)),
            "Phase 2 BM25Retriever",
        )
    )
    strategy_reports.append(
        _bench(
            "phase2_hybrid_rrf",
            lambda q: _ids_and_texts(p2_hybrid.retrieve(q, strategy="rrf", top_k=top_k)),
            "Phase 2 HybridRetriever (RRF)",
        )
    )
    strategy_reports.append(
        _bench(
            "phase3_adaptive",
            lambda q: _ids_and_texts(p3_adaptive.retrieve(q, analysis=analyzer.analyze(q))),
            "Phase 3 AdaptiveRetriever",
        )
    )
    strategy_reports.append(
        _bench(
            "phase3_contextual_mmr",
            _run_contextual,
            "Phase 3 ContextPacker (compression + MMR + budget)",
        )
    )
    strategy_reports.append(
        _bench(
            "phase3_graph",
            lambda q: _ids_and_texts(kg.retrieve(q, top_k=top_k).retrieved_results),
            "Phase 3 KnowledgeGraph traversal",
        )
    )
    strategy_reports.append(
        _bench(
            "phase3_corrective_pipeline",
            _run_pipeline,
            "Phase 3 AdvancedRAGPipeline (aligned chunk_id evaluation)",
        )
    )

    return Phase3BenchmarkReport(
        dataset_size=len(ds.chunks),
        top_k=top_k,
        intent_accuracy=classification_accuracy(pred_intents, exp_intents),
        routing_accuracy=classification_accuracy(pred_routes, exp_routes),
        strategies=strategy_reports,
        failure_cases=failure_cases,
    )
