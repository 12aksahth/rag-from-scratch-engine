"""Runnable Phase 3 examples covering all 10 intelligence, retrieval, context, KG, and CRAG workflows."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunking.models import Chunk  # noqa: E402
from backend.context import ContextPacker, ContextualCompressor, mmr_select  # noqa: E402
from backend.embeddings.deterministic import DeterministicTestEmbedder  # noqa: E402
from backend.generation.deterministic import DeterministicDevGenerator  # noqa: E402
from backend.intelligence import (  # noqa: E402
    DeterministicHyDEGenerator,
    QueryAnalyzer,
    QueryDecomposer,
    QueryRewriter,
    QueryRouter,
)
from backend.knowledge_graph import KnowledgeGraph  # noqa: E402
from backend.orchestration import (  # noqa: E402
    AdvancedRAGPipeline,
    CorrectiveRAGController,
    MultiHopRetriever,
)
from backend.retrieval import AdvancedDenseRetriever, BM25Retriever, HybridRetriever  # noqa: E402
from backend.retrieval.advanced import MultiQueryRetriever  # noqa: E402
from backend.vector_store import InMemoryVectorStore  # noqa: E402


def main() -> None:
    chunks = [
        Chunk(
            text="BM25 uses term frequency and inverse document frequency for lexical scoring.",
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            start_char=0,
            end_char=77,
            metadata={"filename": "bm25.md"},
        ),
        Chunk(
            text="HybridRetriever combines dense search and BM25 using Reciprocal Rank Fusion.",
            chunk_id="c2",
            doc_id="d2",
            chunk_index=0,
            start_char=0,
            end_char=76,
            metadata={"filename": "hybrid.md"},
        ),
        Chunk(
            text="MMR reduces redundancy while preserving relevance under a token budget.",
            chunk_id="c3",
            doc_id="d3",
            chunk_index=0,
            start_char=0,
            end_char=71,
            metadata={"filename": "mmr.txt"},
        ),
    ]

    embedder = DeterministicTestEmbedder(dimension=64)
    store = InMemoryVectorStore()
    store.add(chunks, embedder.embed_batch([c.text for c in chunks]))
    bm25 = BM25Retriever()
    bm25.add_chunks(chunks)
    hybrid = HybridRetriever(
        dense_retriever=AdvancedDenseRetriever(embedder=embedder, vector_store=store),
        sparse_retriever=bm25,
    )

    q = "Compare BM25 and HybridRetriever and then explain MMR"

    # 1. Query Analysis
    analysis = QueryAnalyzer().analyze(q)
    print("1. Query Analysis:", analysis.intent.value, analysis.complexity.value, analysis.entities)

    # 2. Query Rewriting
    rewrites = QueryRewriter().rewrite(q)
    print("2. Query Rewrites:", rewrites.rewrites)

    # 3. Adaptive Routing
    routing = QueryRouter().route(analysis)
    print("3. Adaptive Routing:", routing.selected_strategy, "fallback=", routing.fallback_strategy)

    # 4. Multi-Query Retrieval (+ HyDE)
    hyde = DeterministicHyDEGenerator().generate_hypothetical(q)
    mq_res = MultiQueryRetriever(hybrid).retrieve(
        [*rewrites.rewrites, hyde.hypothetical_text], top_k=3
    )
    print(
        "4. Multi-Query Top-1:", mq_res[0].chunk.chunk_id, "HyDE citable=", hyde.is_citable_evidence
    )

    # 5. Context Compression
    comp_res, stripped = ContextualCompressor().compress(q, mq_res)
    print("5. Context Compression:", len(comp_res), "chunks, stripped_injections=", stripped)

    # 6. MMR
    mmr_res = mmr_select(comp_res, top_k=2, lambda_param=0.7)
    print("6. MMR Selected:", [r.chunk.chunk_id for r, _ in mmr_res])

    # 7. Multi-Hop Retrieval
    decomp = QueryDecomposer().decompose(q)
    mh_res = MultiHopRetriever(hybrid).retrieve(q, decomposition=decomp)
    print("7. Multi-Hop:", len(mh_res.hops), "hops, completed=", mh_res.completed_all_hops)

    # 8. Graph Retrieval
    kg = KnowledgeGraph()
    kg.index_chunks(chunks)
    kg_res = kg.retrieve("HybridRetriever BM25", top_k=2)
    print("8. Graph Retrieval:", len(kg_res.facts), "facts, seeds=", kg_res.seed_entities)

    # 9. Corrective RAG
    crag = CorrectiveRAGController()
    _, assessment, actions = crag.run_with_correction(
        query="nonexistent quantum topic",
        analysis=QueryAnalyzer().analyze("nonexistent quantum topic"),
        initial_results=[],
        fallback_strategy="sparse",
        retrieve_fn=lambda _q, _s: [],
    )
    print("9. Corrective RAG:", assessment.answerability.value, "retries=", len(actions))

    # 10. Full AdvancedRAGPipeline
    pipeline = AdvancedRAGPipeline(
        embedder=embedder,
        generator=DeterministicDevGenerator(),
        context_packer=ContextPacker(max_tokens=400),
    )
    pipeline.ingest_directory(PROJECT_ROOT / "examples" / "sample_docs")
    resp = pipeline.query("How does cosine similarity relate to dot product?")
    print(
        "10. AdvancedRAGPipeline:",
        resp.answerability.value,
        "sources=",
        len(resp.sources),
        f"ms={resp.total_duration_ms:.2f}",
    )


if __name__ == "__main__":
    main()
