"""Reproducible Phase 2 benchmark runner."""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.evaluation.metrics import RetrievalEvaluator
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.dense import AdvancedDenseRetriever
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.reranker import WeightedFeatureReranker
from backend.vector_store.ann import LSHIndex
from backend.vector_store.in_memory import InMemoryVectorStore
from benchmarks.dataset import BenchmarkDataset, build_benchmark_dataset


@dataclass(frozen=True)
class StrategyBenchmarkResult:
    """Measured latency, throughput, memory, and retrieval quality for one strategy."""

    strategy: str
    status: str
    index_build_ms: float
    mean_query_ms: float
    p95_query_ms: float
    qps: float
    peak_memory_kb: float
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    notes: str = ""


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete reproducible benchmark report with environment metadata."""

    dataset_name: str
    dataset_size: int
    embedding_dimension: int
    top_k: int
    repetitions: int
    warmup_runs: int
    environment: dict[str, str]
    results: list[StrategyBenchmarkResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_size": self.dataset_size,
            "embedding_dimension": self.embedding_dimension,
            "top_k": self.top_k,
            "repetitions": self.repetitions,
            "warmup_runs": self.warmup_runs,
            "environment": self.environment,
            "results": [
                {
                    "strategy": r.strategy,
                    "status": r.status,
                    "index_build_ms": round(r.index_build_ms, 3),
                    "mean_query_ms": round(r.mean_query_ms, 3),
                    "p95_query_ms": round(r.p95_query_ms, 3),
                    "qps": round(r.qps, 2),
                    "peak_memory_kb": round(r.peak_memory_kb, 2),
                    "recall_at_k": round(r.recall_at_k, 4),
                    "precision_at_k": round(r.precision_at_k, 4),
                    "mrr": round(r.mrr, 4),
                    "ndcg_at_k": round(r.ndcg_at_k, 4),
                    "notes": r.notes,
                }
                for r in self.results
            ],
        }


def _time_queries(
    fn: Any, queries: list[str], warmup: int, reps: int
) -> tuple[float, float, float]:
    for _ in range(warmup):
        for q in queries:
            fn(q)

    latencies_ms: list[float] = []
    t_total_start = time.perf_counter()
    for _ in range(reps):
        for q in queries:
            t0 = time.perf_counter()
            fn(q)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_total_start
    arr = np.asarray(latencies_ms, dtype=np.float64)
    qps = len(latencies_ms) / total_sec if total_sec > 0 else 0.0
    return float(np.mean(arr)), float(np.percentile(arr, 95)), qps


def run_benchmark_suite(
    *,
    dataset: BenchmarkDataset | None = None,
    embedding_dim: int = 64,
    top_k: int = 5,
    repetitions: int = 3,
    warmup_runs: int = 1,
) -> BenchmarkReport:
    """Execute reproducible Phase 2 retrieval benchmarks."""
    ds = dataset if dataset is not None else build_benchmark_dataset()
    embedder = DeterministicTestEmbedder(dimension=embedding_dim, normalize=True)
    evaluator = RetrievalEvaluator()
    queries = [j.query for j in ds.judgments]

    # 1. Build Dense Store
    tracemalloc.start()
    t0 = time.perf_counter()
    store = InMemoryVectorStore()
    chunk_embs = embedder.embed_batch([c.text for c in ds.chunks])
    store.add(ds.chunks, chunk_embs)
    dense_build_ms = (time.perf_counter() - t0) * 1000.0
    _, dense_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    dense_ret = AdvancedDenseRetriever(embedder=embedder, vector_store=store, default_top_k=top_k)

    # 2. Build BM25 Index
    tracemalloc.start()
    t0 = time.perf_counter()
    bm25_ret = BM25Retriever()
    bm25_ret.add_chunks(ds.chunks)
    bm25_build_ms = (time.perf_counter() - t0) * 1000.0
    _, bm25_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 3. Build LSH ANN Index
    tracemalloc.start()
    t0 = time.perf_counter()
    lsh = LSHIndex(num_tables=16, num_bits=4, seed=42)
    lsh.build(chunk_embs)
    lsh_build_ms = (time.perf_counter() - t0) * 1000.0
    _, lsh_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    hybrid = HybridRetriever(
        dense_retriever=dense_ret, sparse_retriever=bm25_ret, default_top_k=top_k
    )
    reranker = WeightedFeatureReranker()

    results: list[StrategyBenchmarkResult] = []

    def _eval_strategy(
        name: str,
        fn: Any,
        build_ms: float,
        peak_bytes: int,
        notes: str = "",
    ) -> StrategyBenchmarkResult:
        mean_ms, p95_ms, qps = _time_queries(fn, queries, warmup_runs, repetitions)
        retrieved_map = {j.query_id: fn(j.query) for j in ds.judgments}
        report = evaluator.evaluate(ds.judgments, retrieved_map, k=top_k)
        return StrategyBenchmarkResult(
            strategy=name,
            status="EXECUTED",
            index_build_ms=build_ms,
            mean_query_ms=mean_ms,
            p95_query_ms=p95_ms,
            qps=qps,
            peak_memory_kb=peak_bytes / 1024.0,
            recall_at_k=report.mean_recall_at_k,
            precision_at_k=report.mean_precision_at_k,
            mrr=report.mrr,
            ndcg_at_k=report.mean_ndcg_at_k,
            notes=notes,
        )

    results.append(
        _eval_strategy(
            "exact_dense_cosine",
            lambda q: [r.chunk.chunk_id for r in dense_ret.retrieve(q, top_k=top_k)],
            dense_build_ms,
            dense_peak,
            "DeterministicTestEmbedder (offline token-hash baseline)",
        )
    )
    results.append(
        _eval_strategy(
            "bm25_from_scratch",
            lambda q: [r.chunk.chunk_id for r in bm25_ret.retrieve(q, top_k=top_k)],
            bm25_build_ms,
            bm25_peak,
            "Okapi BM25 k1=1.5, b=0.75",
        )
    )
    results.append(
        _eval_strategy(
            "hybrid_weighted",
            lambda q: [
                r.chunk.chunk_id
                for r in hybrid.retrieve(q, strategy="hybrid_weighted", top_k=top_k)
            ],
            dense_build_ms + bm25_build_ms,
            dense_peak + bm25_peak,
            "Min-max normalized 0.5 dense + 0.5 sparse",
        )
    )
    results.append(
        _eval_strategy(
            "hybrid_rrf",
            lambda q: [r.chunk.chunk_id for r in hybrid.retrieve(q, strategy="rrf", top_k=top_k)],
            dense_build_ms + bm25_build_ms,
            dense_peak + bm25_peak,
            "Reciprocal Rank Fusion k=60",
        )
    )
    results.append(
        _eval_strategy(
            "rrf_plus_weighted_rerank",
            lambda q: [
                rr.result.chunk.chunk_id
                for rr in reranker.rerank(
                    q, hybrid.retrieve(q, strategy="rrf", top_k=top_k * 2), top_n=top_k
                )
            ],
            dense_build_ms + bm25_build_ms,
            dense_peak + bm25_peak,
            "Heuristic WeightedFeatureReranker over RRF candidates",
        )
    )
    results.append(
        _eval_strategy(
            "lsh_ann",
            lambda q: [
                ds.chunks[idx].chunk_id
                for idx, _ in lsh.query(
                    embedder.embed_text(q),
                    top_k=top_k,
                    metric="cosine",
                    fallback_to_exact=False,
                )
            ],
            lsh_build_ms,
            lsh_peak,
            "Random hyperplane LSH (16 tables, 4 bits, fallback_to_exact=False)",
        )
    )

    for pkg, label in [("rank_bm25", "external_rank_bm25"), ("faiss", "external_faiss")]:
        if importlib.util.find_spec(pkg) is None:
            results.append(
                StrategyBenchmarkResult(
                    strategy=label,
                    status="NOT RUN",
                    index_build_ms=0.0,
                    mean_query_ms=0.0,
                    p95_query_ms=0.0,
                    qps=0.0,
                    peak_memory_kb=0.0,
                    recall_at_k=0.0,
                    precision_at_k=0.0,
                    mrr=0.0,
                    ndcg_at_k=0.0,
                    notes=f"Optional package '{pkg}' is not installed in this environment.",
                )
            )

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "numpy": np.__version__,
    }

    return BenchmarkReport(
        dataset_name=ds.name,
        dataset_size=len(ds.chunks),
        embedding_dimension=embedding_dim,
        top_k=top_k,
        repetitions=repetitions,
        warmup_runs=warmup_runs,
        environment=env_info,
        results=results,
    )


@dataclass(frozen=True)
class LSHScaleResult:
    """Measured LSH vs. Exact Dense metrics for a single (dataset_size, tables, bits) run."""

    dataset_size: int
    embedding_dim: int
    num_tables: int
    num_bits: int
    top_k: int
    build_ms: float
    peak_memory_kb: float
    exact_mean_ms: float
    exact_p95_ms: float
    lsh_mean_ms: float
    lsh_p95_ms: float
    recall_at_k: float
    avg_candidates: float
    candidate_ratio_pct: float
    avg_returned: float


def run_lsh_scale_benchmarks(
    *,
    dataset_sizes: tuple[int, ...] = (136, 1000, 10000),
    lsh_configs: tuple[tuple[int, int], ...] = ((8, 6), (16, 4), (24, 4), (32, 3)),
    embedding_dim: int = 64,
    top_k: int = 5,
    repetitions: int = 3,
    warmup_runs: int = 1,
) -> list[LSHScaleResult]:
    """Benchmark LSH with fallback_to_exact=False against exact cosine search across scales."""
    from backend.vector_store.math import top_k_search

    embedder = DeterministicTestEmbedder(dimension=embedding_dim, normalize=True)
    results: list[LSHScaleResult] = []

    for total_size in dataset_sizes:
        num_distractors = max(0, total_size - 16)
        ds = build_benchmark_dataset(num_distractors=num_distractors)
        vecs = embedder.embed_batch([c.text for c in ds.chunks])
        q_vecs = [embedder.embed_text(j.query) for j in ds.judgments]

        # Measure Exact Dense baseline on this dataset size
        for _ in range(warmup_runs):
            for qv in q_vecs:
                top_k_search(qv, vecs, k=top_k, metric="cosine")

        exact_lats: list[float] = []
        exact_top_sets: list[set[int]] = []
        for rep in range(repetitions):
            for qv in q_vecs:
                t0 = time.perf_counter()
                ex = top_k_search(qv, vecs, k=top_k, metric="cosine")
                exact_lats.append((time.perf_counter() - t0) * 1000.0)
                if rep == 0:
                    exact_top_sets.append({idx for idx, _ in ex})
        exact_mean = float(np.mean(exact_lats))
        exact_p95 = float(np.percentile(exact_lats, 95))

        for num_tables, num_bits in lsh_configs:
            tracemalloc.start()
            t_b = time.perf_counter()
            lsh = LSHIndex(num_tables=num_tables, num_bits=num_bits, seed=42)
            lsh.build(vecs)
            build_ms = (time.perf_counter() - t_b) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            for _ in range(warmup_runs):
                for qv in q_vecs:
                    lsh.query(qv, top_k=top_k, metric="cosine", fallback_to_exact=False)

            lsh_lats: list[float] = []
            recalls: list[float] = []
            cand_counts: list[int] = []
            ret_counts: list[int] = []

            for rep in range(repetitions):
                for q_idx, qv in enumerate(q_vecs):
                    t0 = time.perf_counter()
                    cands = lsh.query_candidates(qv)
                    approx = lsh.query(qv, top_k=top_k, metric="cosine", fallback_to_exact=False)
                    lsh_lats.append((time.perf_counter() - t0) * 1000.0)
                    if rep == 0:
                        approx_ids = {idx for idx, _ in approx}
                        ex_set = exact_top_sets[q_idx]
                        recalls.append(len(ex_set & approx_ids) / len(ex_set) if ex_set else 1.0)
                        cand_counts.append(len(cands))
                        ret_counts.append(len(approx))

            avg_cands = float(np.mean(cand_counts))
            results.append(
                LSHScaleResult(
                    dataset_size=len(ds.chunks),
                    embedding_dim=embedding_dim,
                    num_tables=num_tables,
                    num_bits=num_bits,
                    top_k=top_k,
                    build_ms=build_ms,
                    peak_memory_kb=peak_bytes / 1024.0,
                    exact_mean_ms=exact_mean,
                    exact_p95_ms=exact_p95,
                    lsh_mean_ms=float(np.mean(lsh_lats)),
                    lsh_p95_ms=float(np.percentile(lsh_lats, 95)),
                    recall_at_k=float(np.mean(recalls)),
                    avg_candidates=avg_cands,
                    candidate_ratio_pct=(avg_cands / len(ds.chunks)) * 100.0,
                    avg_returned=float(np.mean(ret_counts)),
                )
            )
    return results
