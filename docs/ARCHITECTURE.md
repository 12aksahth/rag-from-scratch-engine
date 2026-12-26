# Architecture — Phase 1

## Overview

Phase 1 is organized as a clean, modular Python package under `backend/` with strict separation of concerns between ingestion, chunking, embeddings, vector math/storage, retrieval, generation, configuration, and orchestration.

```text
Document Files (PDF, DOCX, TXT, MD)
        │
        ▼
[backend/ingestion] ──► Document + DocumentMetadata (filename, page, size, doc_id)
        │
        ▼
[backend/chunking]  ──► normalize_text() + Fixed / Overlapping / Recursive chunkers
        │               ──► Chunk (stable chunk_id, span, inherited metadata)
        ▼
[backend/embeddings]──► EmbeddingModel (SentenceTransformerEmbedder | DeterministicTestEmbedder)
        │
        ▼
[backend/vector_store]► InMemoryVectorStore + custom NumPy math (cosine / euclidean / top-K)
        │
        ▼
[backend/retrieval] ──► DenseRetriever + format_grounded_context()
        │
        ▼
[backend/generation]──► LLMGenerator (OpenAICompatibleGenerator | DeterministicDevGenerator)
        │
        ▼
[backend/app]       ──► RAGPipeline -> RAGResponse (answer, sources, context, metadata)
```

## Key Design Decisions

1. **Unified Document & Page Traceability**:
   - `PDFLoader` emits one `Document` per non-empty page with `page_number` and `total_pages` in `DocumentMetadata`. This ensures downstream chunks and `SourceReference` objects preserve exact page citations.
2. **Deterministic Chunk Identifiers**:
   - `Chunk.build_stable_id` hashes `(doc_id, chunk_index, start_char, end_char, text)` with SHA-256, making chunk IDs reproducible across runs without random UUIDs.
3. **Explicit Separation of Test vs. Production Adapters**:
   - `DeterministicTestEmbedder` sets `is_semantic = False` and documents that it uses token hashing for offline tests only.
   - `DeterministicDevGenerator` sets `is_live_llm = False` and explicitly notifies the user when no live LLM provider is configured, rather than pretending to be an LLM.
4. **Vector Math From Scratch**:
   - `backend/vector_store/math.py` implements dot product, L2 norm, normalization, cosine similarity, Euclidean distance, and top-K ranking directly in NumPy with explicit handling of zero vectors, dimension mismatches, non-finite values, and empty matrices.
5. **Phase 1 In-Memory Store Boundary**:
   - `InMemoryVectorStore` implements the `VectorStore` ABC so Phase 2 can introduce persistent storage, inverted/BM25 indexes, and hybrid fusion without breaking the pipeline contract.
