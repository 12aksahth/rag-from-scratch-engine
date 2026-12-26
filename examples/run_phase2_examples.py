"""Working Phase 2 examples covering BM25, Dense, Hybrid, RRF, Filtering, Reranking, Eval, and Benchmarks."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunking.models import Chunk  # noqa: E402
from backend.embeddings.deterministic import DeterministicTestEmbedder  # noqa: E402
from backend.evaluation import QueryJudgment, RetrievalEvaluator  # noqa: E402
from backend.retrieval import (  # noqa: E402
    AdvancedDenseRetriever,
    BM25Retriever,
    HybridRetriever,
    WeightedFeatureReranker,
    reciprocal_rank_fusion,
)
from backend.vector_store import PersistentVectorStore  # noqa: E402
from benchmarks.runner import run_benchmark_suite  # noqa: E402


def main() -> None:
    chunks = [
        Chunk(
            text="Okapi BM25 scores documents using term frequency and inverse document frequency.",
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            start_char=0,
            end_char=80,
            metadata={"file_type": "md", "page_number": 1, "category": "sparse"},
        ),
        Chunk(
            text="Reciprocal Rank Fusion merges dense and sparse ranked lists via 1 / (k + rank).",
            chunk_id="c2",
            doc_id="d2",
            chunk_index=0,
            start_char=0,
            end_char=79,
            metadata={"file_type": "pdf", "page_number": 2, "category": "hybrid"},
        ),
        Chunk(
            text="Cosine similarity measures the normalized inner product between two dense vectors.",
            chunk_id="c3",
            doc_id="d3",
            chunk_index=0,
            start_char=0,
            end_char=82,
            metadata={"file_type": "txt", "page_number": 3, "category": "dense"},
        ),
    ]

    embedder = DeterministicTestEmbedder(dimension=64)
    embeddings = embedder.embed_batch([c.text for c in chunks])

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Persistent Vector Store + Dense Retrieval
        store = PersistentVectorStore(tmp_dir)
        store.add(chunks, embeddings)
        reloaded = PersistentVectorStore(tmp_dir)
        dense = AdvancedDenseRetriever(embedder=embedder, vector_store=reloaded, default_top_k=3)

        # 2. BM25 Sparse Retrieval
        bm25 = BM25Retriever(k1=1.5, b=0.75)
        bm25.add_chunks(chunks)

        query = "How does Reciprocal Rank Fusion combine dense and sparse lists?"
        dense_res = dense.retrieve(query, top_k=3)
        bm25_res = bm25.retrieve(query, top_k=3)

        print("1. Dense Top-1:", dense_res[0].chunk.chunk_id, f"score={dense_res[0].score:.4f}")
        print("2. BM25  Top-1:", bm25_res[0].chunk.chunk_id, f"score={bm25_res[0].score:.4f}")

        # 3 & 4. RRF & Hybrid Retrieval
        rrf_res = reciprocal_rank_fusion([dense_res, bm25_res], k=60, top_k=3)
        hybrid = HybridRetriever(
            dense_retriever=dense, sparse_retriever=bm25, default_strategy="rrf"
        )
        hyb_res = hybrid.retrieve(query, strategy="hybrid_weighted", top_k=3)
        print("3. RRF   Top-1:", rrf_res[0].chunk.chunk_id, f"score={rrf_res[0].score:.6f}")
        print("4. HybW  Top-1:", hyb_res[0].chunk.chunk_id, f"score={hyb_res[0].score:.4f}")

        # 5. Metadata Filtering
        filtered = hybrid.retrieve(
            query,
            strategy="rrf",
            top_k=3,
            metadata_filter={"$and": [{"file_type": "pdf"}, {"page_number": {"$gte": 2}}]},
        )
        print("5. Filtered (pdf & page>=2):", [r.chunk.chunk_id for r in filtered])

        # 6. Reranking
        reranker = WeightedFeatureReranker()
        reranked = reranker.rerank(query, rrf_res, top_n=2)
        print("6. Reranked Top-1:", reranked[0].result.chunk.chunk_id, reranked[0].explanation)

        # 7. Evaluation
        evaluator = RetrievalEvaluator()
        report = evaluator.evaluate(
            [QueryJudgment(query_id="q1", query=query, relevant_ids=frozenset({"c2"}))],
            {"q1": [r.result.chunk.chunk_id for r in reranked]},
            k=2,
        )
        print("7. Eval MRR:", report.mrr, "nDCG@2:", f"{report.mean_ndcg_at_k:.4f}")

        # 8. Benchmark smoke run
        bench = run_benchmark_suite(top_k=3, repetitions=1, warmup_runs=0)
        print(
            "8. Benchmark executed strategies:",
            [r.strategy for r in bench.results if r.status == "EXECUTED"],
        )


if __name__ == "__main__":
    main()
