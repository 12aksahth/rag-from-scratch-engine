"""End-to-end integration tests for the Phase 1 RAG pipeline (offline)."""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument

from backend.app import RAGPipeline, build_pipeline_from_settings
from backend.chunking import RecursiveCharacterChunker
from backend.config import RAGSettings
from backend.embeddings import DeterministicTestEmbedder, SentenceTransformerEmbedder
from backend.generation import DeterministicDevGenerator, OpenAICompatibleGenerator
from tests.unit.test_ingestion import create_minimal_pdf


def test_end_to_end_rag_pipeline_with_all_formats(tmp_path: Path) -> None:
    # 1. Create TXT, MD, DOCX, and PDF fixtures
    txt_file = tmp_path / "vector_math.txt"
    txt_file.write_text(
        "Cosine similarity measures the angle between two vectors. "
        "Normalized vectors have unit L2 norm.",
        encoding="utf-8",
    )

    md_file = tmp_path / "architecture.md"
    md_file.write_text(
        "# Architecture\nPhase 1 uses an InMemoryVectorStore and custom NumPy math.",
        encoding="utf-8",
    )

    docx_file = tmp_path / "ingestion.docx"
    docx_doc = DocxDocument()
    docx_doc.add_paragraph("DOCXLoader extracts paragraphs and table cells reliably.")
    docx_doc.save(str(docx_file))

    pdf_file = tmp_path / "citations.pdf"
    create_minimal_pdf(
        pdf_file,
        [
            "Page one introduces document ingestion.",
            "Page two explains PDF page number preservation for citations.",
        ],
    )

    # 2. Build offline pipeline
    pipeline = RAGPipeline(
        chunker=RecursiveCharacterChunker(chunk_size=200, chunk_overlap=30),
        embedder=DeterministicTestEmbedder(dimension=64),
        generator=DeterministicDevGenerator(),
        default_top_k=3,
        default_metric="cosine",
    )

    chunks = pipeline.ingest_directory(tmp_path)
    assert len(chunks) >= 5
    assert pipeline.vector_store.count() == len(chunks)

    # 3. Query and verify grounded response + metadata traceability
    response = pipeline.query("How does PDF page number preservation work for citations?")
    assert response.query == "How does PDF page number preservation work for citations?"
    assert len(response.sources) == 3
    assert response.generation.is_live_llm is False
    assert response.context

    top_filenames = [src.filename for src in response.sources]
    assert "citations.pdf" in top_filenames
    pdf_sources = [src for src in response.sources if src.filename == "citations.pdf"]
    assert any(src.page_number == 2 for src in pdf_sources)


def test_build_pipeline_from_settings_offline(tmp_path: Path) -> None:
    doc_path = tmp_path / "sample.txt"
    doc_path.write_text(
        "Euclidean distance equals zero when two vectors are identical.",
        encoding="utf-8",
    )

    settings = RAGSettings(
        embedding_provider="deterministic",
        chunk_strategy="fixed",
        chunk_size=120,
        chunk_overlap=20,
        top_k=2,
        similarity_metric="euclidean",
        llm_provider="deterministic",
    )
    pipeline = build_pipeline_from_settings(settings)
    pipeline.ingest_files([doc_path])
    response = pipeline.query("When is Euclidean distance zero?")

    assert len(response.sources) == 1
    assert response.sources[0].filename == "sample.txt"
    assert response.sources[0].metric == "euclidean"


def test_build_pipeline_from_settings_live_providers() -> None:
    settings = RAGSettings(
        embedding_provider="sentence-transformers",
        embedding_model="all-MiniLM-L6-v2",
        llm_provider="openai-compatible",
        llm_api_key="test-key-not-real",
        llm_model="gpt-4o-mini",
    )
    pipeline = build_pipeline_from_settings(settings)
    assert isinstance(pipeline.embedder, SentenceTransformerEmbedder)
    assert isinstance(pipeline.generator, OpenAICompatibleGenerator)
