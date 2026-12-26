"""Unit tests for the Phase 1 InMemoryVectorStore."""

from __future__ import annotations

import numpy as np
import pytest

from backend.chunking.models import Chunk
from backend.vector_store import InMemoryVectorStore, VectorMathError


def _make_chunk(idx: int, text: str) -> Chunk:
    return Chunk(
        text=text,
        chunk_id=f"chk_{idx}",
        doc_id="doc_1",
        chunk_index=idx,
        start_char=idx * 10,
        end_char=idx * 10 + len(text),
        metadata={"filename": "test.txt", "chunk_index": idx},
    )


def test_store_add_get_search_clear() -> None:
    store = InMemoryVectorStore()
    assert store.count() == 0
    assert store.search(np.array([1.0, 0.0], dtype=np.float32)) == []

    chunks = [_make_chunk(0, "alpha"), _make_chunk(1, "beta")]
    embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    ids = store.add(chunks, embs)
    assert ids == ["chk_0", "chk_1"]
    assert store.count() == 2
    assert store.dimension == 2
    assert store.get("chk_0") is not None
    assert store.get("missing") is None
    assert len(store.list_records()) == 2

    results = store.search(np.array([0.9, 0.1], dtype=np.float32), top_k=1, metric="cosine")
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "chk_0"
    assert results[0].rank == 1
    assert results[0].metadata["filename"] == "test.txt"

    store.clear()
    assert store.count() == 0
    assert store.dimension is None


def test_store_validation_errors() -> None:
    store = InMemoryVectorStore()
    c0 = _make_chunk(0, "alpha")
    store.add([c0], np.array([[1.0, 0.0]], dtype=np.float32))

    with pytest.raises(ValueError):
        store.add([], np.empty((0, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        store.add([c0], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    with pytest.raises(VectorMathError):
        store.add([_make_chunk(1, "bad_dim")], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=0)


def test_store_upsert_existing_chunk_id() -> None:
    store = InMemoryVectorStore()
    original = _make_chunk(0, "original text")
    store.add([original], np.array([[1.0, 0.0]], dtype=np.float32))

    updated = _make_chunk(0, "updated text")
    ids = store.add([updated], np.array([[0.0, 1.0]], dtype=np.float32))

    assert ids == ["chk_0"]
    assert store.count() == 1
    record = store.get("chk_0")
    assert record is not None
    assert record.chunk.text == "updated text"

    results = store.search(np.array([0.0, 1.0], dtype=np.float32), top_k=1, metric="cosine")
    assert len(results) == 1
    assert results[0].chunk.text == "updated text"
    assert pytest.approx(1.0, abs=1e-6) == results[0].score
