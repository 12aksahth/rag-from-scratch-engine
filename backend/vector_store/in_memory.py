"""Initial Phase 1 in-memory vector store.

NOTE: This is an intentionally simple in-memory vector store for Phase 1
prototyping and testing. It is NOT a persistent or indexed production vector
database; persistence and ANN/BM25 indexing are planned for Phase 2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from backend.chunking.models import Chunk
from backend.vector_store.base import VectorRecord, VectorSearchResult, VectorStore
from backend.vector_store.math import VectorMathError, top_k_search


class InMemoryVectorStore(VectorStore):
    """Phase 1 in-memory vector store backed by a NumPy matrix."""

    def __init__(self) -> None:
        self._records: list[VectorRecord] = []
        self._id_to_index: dict[str, int] = {}
        self._matrix: NDArray[np.float32] | None = None
        self._dimension: int | None = None

    @property
    def dimension(self) -> int | None:
        """Return the vector dimensionality enforced by this store, or None if empty."""
        return self._dimension

    def add(self, chunks: Sequence[Chunk], embeddings: NDArray[np.float32]) -> list[str]:
        if not chunks:
            raise ValueError("Cannot add empty chunks sequence to vector store.")

        emb_array = np.asarray(embeddings, dtype=np.float32)
        if emb_array.ndim == 1:
            emb_array = emb_array.reshape(1, -1)
        if emb_array.ndim != 2:
            raise VectorMathError(f"Expected 2D embeddings array, got shape {emb_array.shape}.")
        if emb_array.shape[0] != len(chunks):
            raise ValueError(
                f"Mismatch between chunk count ({len(chunks)}) and embedding rows ({emb_array.shape[0]})."
            )
        if not np.all(np.isfinite(emb_array)):
            raise VectorMathError("Embeddings contain NaN or Inf values.")

        dim = emb_array.shape[1]
        if self._dimension is not None and dim != self._dimension:
            raise VectorMathError(
                f"Embedding dimension {dim} does not match store dimension {self._dimension}."
            )
        self._dimension = dim

        added_ids: list[str] = []
        new_rows: list[NDArray[np.float32]] = []
        for idx, chunk in enumerate(chunks):
            vec = emb_array[idx]
            if chunk.chunk_id in self._id_to_index:
                existing_pos = self._id_to_index[chunk.chunk_id]
                self._records[existing_pos] = VectorRecord(chunk=chunk, embedding=vec)
                if self._matrix is not None:
                    self._matrix[existing_pos] = vec
            else:
                pos = len(self._records)
                self._records.append(VectorRecord(chunk=chunk, embedding=vec))
                self._id_to_index[chunk.chunk_id] = pos
                new_rows.append(vec)
            added_ids.append(chunk.chunk_id)

        if new_rows:
            stacked = np.vstack(new_rows).astype(np.float32)
            self._matrix = (
                stacked
                if self._matrix is None
                else np.vstack([self._matrix, stacked]).astype(np.float32)
            )

        return added_ids

    def get(self, record_id: str) -> VectorRecord | None:
        pos = self._id_to_index.get(record_id)
        if pos is None:
            return None
        return self._records[pos]

    def list_records(self) -> list[VectorRecord]:
        return list(self._records)

    def count(self) -> int:
        return len(self._records)

    def search(
        self,
        query_embedding: NDArray[np.float32],
        *,
        top_k: int = 3,
        metric: str = "cosine",
    ) -> list[VectorSearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if self._matrix is None or not self._records:
            return []

        ranked = top_k_search(query_embedding, self._matrix, k=top_k, metric=metric)
        results: list[VectorSearchResult] = []
        for rank, (row_idx, score) in enumerate(ranked, start=1):
            record = self._records[row_idx]
            results.append(
                VectorSearchResult(
                    chunk=record.chunk,
                    score=score,
                    metric=metric.strip().lower(),
                    rank=rank,
                    metadata=dict(record.chunk.metadata),
                )
            )
        return results

    def clear(self) -> None:
        self._records.clear()
        self._id_to_index.clear()
        self._matrix = None
        self._dimension = None
