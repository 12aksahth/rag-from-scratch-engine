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

## Phase 3 Scope — Advanced RAG & Intelligence Engine

Phase 3 adds query intelligence, hierarchical/windowed retrieval, context engineering, knowledge graph RAG, multi-hop retrieval, and self-reflective corrective RAG:

- **Query Intelligence** (`backend/intelligence/`): `QueryAnalyzer` (intent, complexity, entities, ambiguity), `QueryRewriter`, `QueryDecomposer` (with cycle detection), `DeterministicHyDEGenerator` / `LLMHyDEGenerator`, and `QueryRouter`.
- **Advanced Retrieval** (`backend/retrieval/advanced/`): `ParentChildRetriever`, `SentenceWindowRetriever`, `MultiQueryRetriever`, and `AdaptiveRetriever`.
- **Context Engineering** (`backend/context/`): `ContextualCompressor` (with untrusted instruction sanitization), `mmr_select` (Maximal Marginal Relevance), and `ContextPacker` (token-budget packing + audit decisions).
- **Knowledge Graph RAG** (`backend/knowledge_graph/`): `HeuristicRelationExtractor` and `KnowledgeGraph` with bounded BFS traversal, provenance tracking, and conflict detection.
- **Multi-Hop & Corrective RAG** (`backend/orchestration/`): `MultiHopRetriever`, `CorrectiveRAGController` (bounded retries + abstention), and `AdvancedRAGPipeline` with full `ExecutionTraceStep` reporting.
- **Phase 3 Evaluation & Benchmarks**: `backend/evaluation/phase3_metrics.py` and `benchmarks/phase3_benchmarks.py`.

Run Phase 3 examples and benchmarks:

```powershell
.\.venv\Scripts\python.exe examples\run_phase3_examples.py
.\.venv\Scripts\python.exe benchmarks\run_phase3_benchmarks.py
```

## Phase 4 Scope — Generation, Evaluation & Security Engine

Phase 4 adds production-minded generation reliability, claim-level citation grounding, hallucination/contradiction detection, security defenses, observability, and reproducible evaluation:

- **Advanced Generation** (`backend/generation/`): `RetryPolicy` (bounded exponential backoff with jitter), `FallbackGenerator`, `LocalModelAdapter` / `DeterministicLocalGenerator`, `StructuredOutputValidator` + `generate_structured` (bounded JSON repair), `stream_generate`, and normalized provider errors (`ProviderAuthenticationError`, `ProviderRateLimitError`, `ProviderTimeoutError`, `MalformedProviderResponseError`).
- **Grounding & Citations** (`backend/grounding/`): `DeterministicClaimExtractor`, `CitationParser`, `CitationValidator` (rejects unknown/malformed citations), `CitationFormatter`, and `EvidenceAttributor`.
- **Reliability & Verification** (`backend/reliability/`): `HeuristicFaithfulnessVerifier`, `ContradictionDetector`, `UncertaintyEstimator`, `AbstentionPolicy`, and bounded `VerificationLoop`.
- **Security Engine** (`backend/security/`): `PromptInjectionDetector`, `wrap_untrusted_context`, `SecretScanner` / `redact_secrets`, `PIIDetector` / `redact_pii`, `InputValidator`, `OutputValidator`, and `SecurityPolicy`.
- **Observability & Cost Tracking** (`backend/observability/`): `PipelineTracer`, `InMemoryEventRecorder`, `LoggingEventRecorder` (secret-redacting), and explicit `CostCalculator`.
- **Phase 4 Evaluation & Pipeline** (`backend/evaluation/phase4_metrics.py`, `evaluation_runner.py`, `backend/orchestration/phase4_pipeline.py`): `Phase4RAGPipeline`, versioned `Phase4EvalDataset`, JSON/Markdown reporting, and `benchmarks/run_phase4_benchmarks.py`.

Run Phase 4 examples and benchmarks:

```powershell
.\.venv\Scripts\python.exe examples\run_phase4_examples.py
.\.venv\Scripts\python.exe benchmarks\run_phase4_benchmarks.py
```

### Security Limitations
Pattern-based prompt-injection and PII detectors reduce risk but cannot guarantee 100% detection against novel obfuscated inputs; always pair with least-privilege execution boundaries.

## Documentation

- [Architecture (Phase 1)](docs/ARCHITECTURE.md)
- [Phase 2 Architecture](docs/phase2_architecture.md)
- [Phase 3 Architecture](docs/phase3_architecture.md)
- [Phase 4 Architecture](docs/phase4_architecture.md)
- [Generation Engine](docs/generation_engine.md)
- [Grounded Generation & Citations](docs/grounded_generation_and_citations.md)
- [Hallucination & Reliability](docs/hallucination_and_reliability.md)
- [Phase 4 Evaluation](docs/phase4_evaluation.md)
- [Phase 4 Security](docs/phase4_security.md)
- [Observability & Cost Tracking](docs/observability_and_cost_tracking.md)
- [Phase 4 Benchmarks](docs/phase4_benchmarks.md)
- [Query Intelligence](docs/query_intelligence.md)
- [Context Engineering & MMR](docs/context_engineering.md)
- [Multi-Hop & Knowledge Graph RAG](docs/multi_hop_and_graph_rag.md)
- [Corrective RAG](docs/corrective_rag.md)
- [Phase 3 Evaluation & Benchmarks](docs/phase3_evaluation_and_benchmarks.md)
- [Phase 3 Industry & Research Comparison](docs/phase3_industry_comparison.md)
- [BM25 Explained](docs/bm25_explained.md)
- [Hybrid Retrieval](docs/hybrid_retrieval.md)
- [Reranking](docs/reranking.md)
- [Approximate Nearest Neighbors](docs/approximate_nearest_neighbors.md)
- [Evaluation Metrics](docs/evaluation_metrics.md)
- [Benchmark Methodology](docs/benchmark_methodology.md)
- [Industry Comparison](docs/industry_comparison.md)
- [Five-Phase Roadmap](docs/ROADMAP.md)
- [Development Guide](docs/DEVELOPMENT.md)
