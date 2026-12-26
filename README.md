# RAG From Scratch Engine (Phase 1)

An independent, modular Retrieval-Augmented Generation (RAG) engineering platform built from first principles.

## Phase 1 Scope

Phase 1 delivers the **Foundation and Core RAG Engine**:

- **Document Ingestion**: Unified `Document` and `DocumentMetadata` models with loaders for **PDF**, **DOCX**, **TXT**, and **Markdown** (`.md`, `.markdown`), including size/extension validation and graceful handling of empty or corrupted files.
- **Text Processing & Chunking**: Unicode/whitespace normalization plus **fixed-size**, **overlapping**, and **recursive character** chunking with stable deterministic chunk IDs and full metadata preservation.
- **Embedding Engine**: Replaceable `EmbeddingModel` interface with a lazy-loaded `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2` default) and a clearly labelled `DeterministicTestEmbedder` for offline unit/integration tests.
- **Custom Vector Mathematics**: NumPy implementations from scratch for dot product, L2 norm, vector normalization, cosine similarity, Euclidean distance, and top-K ranking.
- **Initial Vector Storage**: Extensible `VectorStore` interface and `InMemoryVectorStore` (Phase 1 in-memory store, designed for Phase 2 persistence and indexing).
- **End-to-End RAG Pipeline**: `RAGPipeline` orchestrating ingestion, chunking, embedding, retrieval, grounded context formatting, and configurable generation (`OpenAICompatibleGenerator` when configured, or `DeterministicDevGenerator` for offline development).

## Quick Start (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples\run_rag_example.py
```

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=backend --cov-report=term-missing
```

## Phase 2 Scope — Advanced Retrieval Engine

Phase 2 extends the core RAG engine with custom, measurable retrieval algorithms:

- **Persistent Vector Store**: `PersistentVectorStore` using versioned JSON manifest + `.npy` matrix, atomic file writes, SHA-256 integrity checks, update/delete/batch ops, and index rebuild.
- **Advanced Dense Retrieval**: `AdvancedDenseRetriever` supporting `cosine`, `dot`, and `euclidean` metrics, vectorized batch queries, score thresholds, and metadata filters.
- **BM25 Sparse Retrieval**: `BM25Retriever` implemented from scratch with `Tokenizer` abstraction, incremental add/delete, and configurable `k1` / `b`.
- **Hybrid Retrieval & RRF**: `HybridRetriever`, `reciprocal_rank_fusion`, and `weighted_score_fusion` (min-max normalized) supporting `dense`, `sparse`, `hybrid_weighted`, and `rrf`.
- **Metadata Filtering**: Safe, non-`eval()` filter engine supporting `$eq`, `$ne`, `$gt`, `$lt`, `$gte`, `$lte`, `$in`, `$not_in`, `$and`, and `$or`.
- **Reranking**: `ScoreReranker`, `WeightedFeatureReranker`, and optional `CrossEncoderReranker`.
- **Approximate Nearest-Neighbor Indexing**: `LSHIndex` (multi-table random hyperplane LSH) with recall and latency comparison against exact search.
- **Evaluation & Benchmark Laboratory**: Precision@K, Recall@K, MRR, DCG@K, nDCG@K, Hit Rate@K, MAP, and reproducible benchmarks under `benchmarks/`.

Run Phase 2 examples and benchmarks:

```powershell
.\.venv\Scripts\python.exe examples\run_phase2_examples.py
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py
```

## Documentation

- [Architecture (Phase 1)](docs/ARCHITECTURE.md)
- [Phase 2 Architecture](docs/phase2_architecture.md)
- [BM25 Explained](docs/bm25_explained.md)
- [Hybrid Retrieval](docs/hybrid_retrieval.md)
- [Reranking](docs/reranking.md)
- [Approximate Nearest Neighbors](docs/approximate_nearest_neighbors.md)
- [Evaluation Metrics](docs/evaluation_metrics.md)
- [Benchmark Methodology](docs/benchmark_methodology.md)
- [Industry Comparison](docs/industry_comparison.md)
- [Five-Phase Roadmap](docs/ROADMAP.md)
- [Development Guide](docs/DEVELOPMENT.md)
