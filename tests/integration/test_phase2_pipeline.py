"""End-to-end Phase 2 integration tests: ingestion -> persistent store -> hybrid RRF -> rerank -> RAGResponse."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app import RAGPipeline, build_pipeline_from_settings
from backend.chunking import RecursiveCharacterChunker
from backend.chunking.models import Chunk
from backend.config import RAGSettings
from backend.embeddings import DeterministicTestEmbedder
from backend.generation import DeterministicDevGenerator
from backend.ingestion.models import Document, DocumentMetadata
from backend.retrieval import WeightedFeatureReranker
from backend.vector_store import PersistentVectorStore


def test_phase2_persistent_hybrid_rerank_pipeline(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "bm25.md").write_text(
        "BM25 uses term frequency, inverse document frequency, and length normalization.",
        encoding="utf-8",
    )
    (docs_dir / "rrf.txt").write_text(
        "Reciprocal Rank Fusion merges dense and sparse rankings using 1 / (k + rank).",
        encoding="utf-8",
    )
    store_dir = tmp_path / "persisted_store"

    # 1. Ingest into PersistentVectorStore
    settings = RAGSettings(
        embedding_provider="deterministic",
        chunk_strategy="recursive",
        chunk_size=200,
        chunk_overlap=20,
        top_k=2,
        retrieval_strategy="rrf",
        use_persistent_store=True,
        vector_store_dir=str(store_dir),
        rerank_strategy="weighted",
        llm_provider="deterministic",
    )
    pipeline = build_pipeline_from_settings(settings)
    chunks = pipeline.ingest_directory(docs_dir)
    assert len(chunks) >= 2
    assert isinstance(pipeline.vector_store, PersistentVectorStore)

    # 2. Reload PersistentVectorStore in a new RAGPipeline (simulating restart)
    reloaded_store = PersistentVectorStore(store_dir)
    reloaded_pipeline = RAGPipeline(
        chunker=RecursiveCharacterChunker(chunk_size=200, chunk_overlap=20),
        embedder=DeterministicTestEmbedder(),
        vector_store=reloaded_store,
        generator=DeterministicDevGenerator(),
        default_strategy="rrf",
        reranker=WeightedFeatureReranker(),
    )

    resp = reloaded_pipeline.query(
        "How does Reciprocal Rank Fusion merge rankings?",
        top_k=2,
        metadata_filter={"file_type": "txt"},
    )
    assert len(resp.sources) == 1
    assert resp.sources[0].filename == "rrf.txt"
    assert "Reciprocal Rank Fusion" in resp.answer


def test_pipeline_index_consistency_duplicates_deletion_and_failure(tmp_path: Path) -> None:
    doc_file = tmp_path / "doc.txt"
    doc_file.write_text("BM25 and dense vectors stay synchronized.", encoding="utf-8")

    pipeline = RAGPipeline(
        chunker=RecursiveCharacterChunker(chunk_size=200, chunk_overlap=20),
        embedder=DeterministicTestEmbedder(),
        generator=DeterministicDevGenerator(),
        default_strategy="rrf",
    )

    # Initial ingestion + duplicate ingestion should not duplicate entries in either index
    c1 = pipeline.ingest_files([doc_file])
    c2 = pipeline.ingest_files([doc_file])
    assert len(c1) == len(c2) == 1
    assert pipeline.vector_store.count() == 1
    assert pipeline.bm25_retriever.corpus_size == 1

    # Pipeline-level deletion removes from both indexes
    del_res = pipeline.delete_chunks([c1[0].chunk_id])
    assert del_res == {"vector_store_deleted": 1, "bm25_deleted": 1}
    assert pipeline.vector_store.count() == 0
    assert pipeline.bm25_retriever.corpus_size == 0

    # Re-ingestion works cleanly
    pipeline.ingest_files([doc_file])
    assert pipeline.vector_store.count() == 1
    assert pipeline.bm25_retriever.corpus_size == 1

    # Failure in BM25 rolls back newly inserted chunks from vector_store
    doc2 = tmp_path / "doc2.txt"
    doc2.write_text("Second document that triggers BM25 failure.", encoding="utf-8")

    def _boom(_chunks):
        raise ValueError("bm25 failure")

    orig_add_chunks = pipeline.bm25_retriever.add_chunks
    pipeline.bm25_retriever.add_chunks = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="BM25Retriever"):
        pipeline.ingest_files([doc2])
    assert pipeline.vector_store.count() == 1

    # Failure when updating an EXISTING chunk ID rolls back to the prior chunk text & embedding
    existing_chunk = pipeline.vector_store.list_records()[0].chunk
    prior_text = existing_chunk.text
    updated_doc = Document(
        text="Completely overwritten text that should roll back.",
        metadata=DocumentMetadata(
            filename="doc.txt",
            source_path=str(doc_file),
            file_type="txt",
            file_size_bytes=50,
        ),
        doc_id=existing_chunk.doc_id,
    )
    # Force chunker to emit the same chunk_id as existing_chunk
    updated_chunk = Chunk(
        text="Completely overwritten text that should roll back.",
        chunk_id=existing_chunk.chunk_id,
        doc_id=existing_chunk.doc_id,
        chunk_index=0,
        start_char=0,
        end_char=50,
        metadata=dict(existing_chunk.metadata),
    )
    orig_chunk_docs = pipeline.chunker.chunk_documents
    pipeline.chunker.chunk_documents = lambda _docs: [updated_chunk]  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="BM25Retriever"):
        pipeline.ingest_documents([updated_doc])
    pipeline.chunker.chunk_documents = orig_chunk_docs  # type: ignore[method-assign]
    pipeline.bm25_retriever.add_chunks = orig_add_chunks  # type: ignore[method-assign]

    restored = pipeline.vector_store.get(existing_chunk.chunk_id)
    assert restored is not None
    assert restored.chunk.text == prior_text
