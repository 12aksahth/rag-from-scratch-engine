# Phase 2 Architecture — Advanced Retrieval Engine

## Overview

Phase 2 transforms the Phase 1 foundation into a multi-strategy, measurable retrieval engine while preserving all Phase 1 public interfaces (`RAGPipeline`, `InMemoryVectorStore`, `DenseRetriever`).

```mermaid
flowchart TD
    Q["User Query + Optional Metadata Filter"] --> H["HybridRetriever"]
    H -->|"dense / hybrid / rrf"| D["AdvancedDenseRetriever"]
    H -->|"sparse / hybrid / rrf"| S["BM25Retriever"]
    D --> VS["VectorStore (InMemoryVectorStore | PersistentVectorStore)"]
    D --> F["Metadata Filter Engine"]
    S --> F
    D -->|"Dense Candidates"| FUSE["Fusion (RRF | Weighted Min-Max)"]
    S -->|"Sparse Candidates"| FUSE
    FUSE --> RR["Reranker (Score | WeightedFeature | CrossEncoder)"]
    RR --> CTX["format_grounded_context() -> RAGPipeline"]
    VS -.->|"Recall/Latency Eval"| ANN["LSHIndex (Approximate NN)"]
    H -.->|"Offline Metrics"| EVAL["RetrievalEvaluator (P@K, R@K, MRR, nDCG, MAP)"]
```

## Key Design Decisions

1. **Non-`eval()` Metadata Filtering**: Structured dict/dataclass predicates (`$eq`, `$ne`, `$gt`, `$lt`, `$gte`, `$lte`, `$in`, `$not_in`, `$and`, `$or`) are validated before evaluation and shared across dense, sparse, and persistent store queries.
2. **Atomic Persistent Vector Store**: `PersistentVectorStore` writes `embeddings.npy` (`allow_pickle=False`) and `manifest.json` via temporary files + `os.replace()`, protected by a SHA-256 checksum and explicit `STORAGE_VERSION = "2.0.0"`.
3. **Strict Score Calibration**: Incompatible raw scales (cosine `[-1, 1]` vs. BM25 `[0, inf)`) are never added directly; `HybridRetriever` uses either rank-based `reciprocal_rank_fusion` or per-list min-max normalized `weighted_score_fusion`.
4. **Phase 1 Backward Compatibility**: `RAGPipeline.query(...)` defaults to `strategy="dense"` and `InMemoryVectorStore`, so existing Phase 1 callers and tests continue working unchanged.

## Known Limitations & Phase 3 Roadmap

- `PersistentVectorStore` is a single-node local file store, not a distributed database.
- `LSHIndex` is an educational random-projection index, not a production HNSW/IVF engine.
- **Phase 3** will add query rewriting, multi-query decomposition, parent-child retrieval, contextual compression, Knowledge Graph RAG, and Agentic RAG.
