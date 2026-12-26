"""Unit tests for the Phase 1 InMemoryVectorStore."""

from __future__ import annotations

import numpy as np
import pytest

from backend.chunking.models import Chunk
from backend.vector_store import (
    InMemoryVectorStore,
    VectorMathError,
    VectorRecord,
    VectorSearchResult,
    VectorStore,
)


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


def test_default_vector_store_search_batch_forwards_filter_and_threshold() -> None:
    class MinimalStore(VectorStore):
        def __init__(self) -> None:
            self._inner = InMemoryVectorStore()

        def add(self, chunks, embeddings):
            return self._inner.add(chunks, embeddings)

        def get(self, record_id: str) -> VectorRecord | None:
            return self._inner.get(record_id)

        def list_records(self) -> list[VectorRecord]:
            return self._inner.list_records()

        def count(self) -> int:
            return self._inner.count()

        def search(
            self,
            query_embedding,
            *,
            top_k: int = 3,
            metric: str = "cosine",
            metadata_filter=None,
            score_threshold=None,
        ) -> list[VectorSearchResult]:
            return self._inner.search(
                query_embedding,
                top_k=top_k,
                metric=metric,
                metadata_filter=metadata_filter,
                score_threshold=score_threshold,
            )

        def clear(self) -> None:
            self._inner.clear()

    store = MinimalStore()
    c0 = Chunk(
        text="a",
        chunk_id="c0",
        doc_id="d",
        chunk_index=0,
        start_char=0,
        end_char=1,
        metadata={"tag": "keep"},
    )
    c1 = Chunk(
        text="b",
        chunk_id="c1",
        doc_id="d",
        chunk_index=1,
        start_char=1,
        end_char=2,
        metadata={"tag": "drop"},
    )
    store.add([c0, c1], np.array([[1.0, 0.0], [0.99, 0.1]], dtype=np.float32))

    # Uses default VectorStore.search_batch()
    batch = store.search_batch(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        top_k=2,
        metric="cosine",
        metadata_filter={"tag": "keep"},
        score_threshold=0.5,
    )
    assert [r.chunk.chunk_id for r in batch[0]] == ["c0"]
    assert batch[1] == []


def test_score_threshold_across_all_metrics_single_and_batch() -> None:
    store = InMemoryVectorStore()
    chunks = [_make_chunk(0, "a"), _make_chunk(1, "b"), _make_chunk(2, "c")]
    embs = np.array([[2.0, 0.0], [0.9, 0.0], [0.2, 0.0]], dtype=np.float32)
    store.add(chunks, embs)
    q = np.array([1.0, 0.0], dtype=np.float32)

    # Cosine: all >= 0.99 -> c0, c1, c2 (top_k=2 keeps 2)
    cos_single = store.search(q, top_k=2, metric="cosine", score_threshold=0.99)
    cos_batch = store.search_batch(
        q.reshape(1, -1), top_k=2, metric="cosine", score_threshold=0.99
    )[0]
    assert [r.chunk.chunk_id for r in cos_single] == ["chk_0", "chk_1"]
    assert [r.chunk.chunk_id for r in cos_batch] == ["chk_0", "chk_1"]

    # Dot: q=[1,0] -> dots are 2.0, 0.9, 0.2; threshold=0.85 drops chk_2
    dot_single = store.search(q, top_k=3, metric="dot", score_threshold=0.85)
    dot_batch = store.search_batch(q.reshape(1, -1), top_k=3, metric="dot", score_threshold=0.85)[0]
    assert [r.chunk.chunk_id for r in dot_single] == ["chk_0", "chk_1"]
    assert [r.chunk.chunk_id for r in dot_batch] == ["chk_0", "chk_1"]

    # Euclidean: dists to [1,0] are 1.0, 0.1, 0.8; threshold=0.85 keeps chk_1 (0.1) and chk_2 (0.8)
    euc_single = store.search(q, top_k=2, metric="euclidean", score_threshold=0.85)
    euc_batch = store.search_batch(
        q.reshape(1, -1), top_k=2, metric="euclidean", score_threshold=0.85
    )[0]
    assert [r.chunk.chunk_id for r in euc_single] == ["chk_1", "chk_2"]
    assert [r.chunk.chunk_id for r in euc_batch] == ["chk_1", "chk_2"]
