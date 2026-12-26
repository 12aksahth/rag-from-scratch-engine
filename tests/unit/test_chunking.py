"""Unit tests for text normalization and chunking strategies."""

from __future__ import annotations

import pytest

from backend.chunking import (
    FixedSizeChunker,
    OverlappingChunker,
    RecursiveCharacterChunker,
    create_chunker,
    normalize_text,
)
from backend.ingestion.models import Document, DocumentMetadata


def _make_doc(text: str, page_number: int | None = 2) -> Document:
    meta = DocumentMetadata(
        filename="report.pdf",
        source_path="/tmp/report.pdf",
        file_type="pdf",
        file_size_bytes=len(text),
        page_number=page_number,
        total_pages=5,
    )
    return Document(text=text, metadata=meta)


def test_normalize_text() -> None:
    raw = "  Hello\u00a0\u00a0world\r\n\r\n\r\nLine\x00 two   here  "
    cleaned = normalize_text(raw)
    assert cleaned == "Hello world\n\nLine two here"

    collapsed = normalize_text(raw, lowercase=True, preserve_newlines=False)
    assert collapsed == "hello world line two here"

    with pytest.raises(TypeError):
        normalize_text(123)  # type: ignore[arg-type]


def test_fixed_and_overlapping_chunkers() -> None:
    doc = _make_doc("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    fixed = FixedSizeChunker(chunk_size=10, chunk_overlap=0)
    chunks = fixed.chunk_document(doc)
    assert [c.text for c in chunks] == ["ABCDEFGHIJ", "KLMNOPQRST", "UVWXYZ"]
    assert all(c.metadata["filename"] == "report.pdf" for c in chunks)
    assert all(c.metadata["page_number"] == 2 for c in chunks)
    assert all(c.metadata["chunk_strategy"] == "fixed" for c in chunks)

    overlap = OverlappingChunker(chunk_size=10, chunk_overlap=4)
    ov_chunks = overlap.chunk_document(doc)
    assert ov_chunks[0].text == "ABCDEFGHIJ"
    assert ov_chunks[1].text == "GHIJKLMNOP"
    assert ov_chunks[1].text[:4] == ov_chunks[0].text[-4:]


def test_recursive_chunker_and_stable_ids() -> None:
    text = (
        "Paragraph one has two sentences. Here is the second sentence.\n\n"
        "Paragraph two is also moderately sized so it splits cleanly across boundaries."
    )
    doc = _make_doc(text)
    chunker = RecursiveCharacterChunker(chunk_size=70, chunk_overlap=15)
    chunks_a = chunker.chunk_document(doc)
    chunks_b = chunker.chunk_document(doc)

    assert len(chunks_a) >= 2
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert all(c.doc_id == doc.doc_id for c in chunks_a)
    assert all(len(c.text) <= 70 for c in chunks_a)
    assert [c.chunk_index for c in chunks_a] == list(range(len(chunks_a)))

    # Verify overlap is retained when it fits within chunk_size, and never exceeds chunk_size
    tight_doc = _make_doc("Alpha beta gamma delta. Epsilon zeta eta theta. Iota kappa lambda mu.")
    tight_chunker = RecursiveCharacterChunker(chunk_size=35, chunk_overlap=10)
    tight_chunks = tight_chunker.chunk_document(tight_doc)
    assert len(tight_chunks) >= 2
    assert all(len(c.text) <= 35 for c in tight_chunks)
    assert any(
        tight_chunks[i - 1].text.split()[-1] in tight_chunks[i].text
        for i in range(1, len(tight_chunks))
    )


def test_chunker_validation_and_factory() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        OverlappingChunker(chunk_size=10, chunk_overlap=0)
    with pytest.raises(ValueError):
        create_chunker("unknown")

    assert isinstance(
        create_chunker("recursive", chunk_size=100, chunk_overlap=10), RecursiveCharacterChunker
    )
