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

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Five-Phase Roadmap](docs/ROADMAP.md)
- [Development Guide](docs/DEVELOPMENT.md)
