# Five-Phase Master Roadmap

- **Phase 1 — Foundation and Core RAG Engine** *(Current)*
  - Repository architecture, environment config, PDF/DOCX/TXT/MD ingestion, text normalization, fixed/overlapping/recursive chunking, embedding interface + Sentence Transformers + test embedder, custom NumPy vector math, initial in-memory vector store, end-to-end RAG pipeline, configurable generation, unit/integration tests, and documentation.
- **Phase 2 — Advanced Retrieval Engine**
  - Custom persistent vector database, efficient indexing, BM25 from scratch, dense/sparse/hybrid search, Reciprocal Rank Fusion, metadata filtering, cross-encoder reranking, FAISS comparisons, and retrieval benchmarks.
- **Phase 3 — Advanced RAG and Intelligence**
  - Query rewriting, multi-query retrieval, query decomposition, parent-child retrieval, contextual compression, multi-hop reasoning, knowledge graph construction, Graph RAG, and Agentic/adaptive/self-corrective RAG.
- **Phase 4 — Generation, Evaluation and Security**
  - Multi-provider LLMs, local model support, streaming, structured responses, citation validation, faithfulness/precision/recall/MRR/nDCG/hallucination evaluation, RAGAS comparisons, prompt injection protection, secure document processing, and access control.
- **Phase 5 — Production Application**
  - FastAPI backend, React + TypeScript frontend, authentication, multi-KB management, chat interface + history + streaming, source viewer, analytics dashboard, PostgreSQL, Docker, deployment, and release.
