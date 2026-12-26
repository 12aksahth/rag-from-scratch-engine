# Industry Comparison

This document separates **factual architectural capabilities** from **measured benchmark results** (see `benchmarks/run_benchmarks.py`).

## Capability Comparison

| System | Our Phase 2 Implementation | FAISS | ChromaDB | `rank-bm25` | Sentence Transformers |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Role** | Educational & modular RAG retrieval engine from scratch | C++ vector similarity & ANN library | Embedded/client-server vector database | Python BM25 library | Neural embedding & cross-encoder library |
| **Indexing** | Exact NumPy + educational `LSHIndex` | Flat, IVF, PQ, HNSW | HNSW + SQLite/DuckDB metadata | In-memory BM25 variants | N/A (model inference) |
| **Persistence** | `PersistentVectorStore` (JSON + `.npy`, SHA-256, atomic replace) | Binary index files (`write_index`) | Built-in local/server persistence | None built-in | Local HF model cache |
| **Filtering** | Safe AST/dict filter engine (`$eq`, `$ne`, ranges, `$in`, `$and`/`$or`) | Limited / ID-selector based | Rich metadata `where` filters | None | N/A |
| **Sparse / Hybrid** | `BM25Retriever` + `HybridRetriever` (weighted + RRF) | Dense only | Dense (+ external/hybrid) | Sparse BM25 only | Cross-encoder reranking |
| **Integration Status** | **Our implementation** | **External reference** (`NOT RUN` unless installed) | **External reference** | **External reference** (`NOT RUN` unless installed) | **Optional adapter** (`SentenceTransformerEmbedder`, `CrossEncoderReranker`) |

## Trade-offs & Deferred Scope

- **Our Engine vs. FAISS/ChromaDB**: Our NumPy matrix + `LSHIndex` prioritizes transparency, zero-C++-build portability on Windows, and exact reproducibility over billion-scale ANN throughput.
- **Deferred to Phase 3–5**: Knowledge Graph RAG, Agentic RAG, RAGAS evaluation, FastAPI server, and PostgreSQL/pgvector-grade production storage.
