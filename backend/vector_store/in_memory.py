"""Initial Phase 1 in-memory vector store.

NOTE: This is an intentionally simple in-memory vector store for Phase 1
prototyping and testing. It is NOT a persistent or indexed production vector
database; persistence and ANN/BM25 indexing are planned for Phase 2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.chunking.models import Chunk
from backend.retrieval.filters import matches_filter, validate_filter
from backend.vector_store.base import VectorRecord, VectorSearchResult, VectorStore
from backend.vector_store.math import VectorMathError, batch_top_k_search, top_k_search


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

    def delete(self, record_ids: Sequence[str]) -> int:
        if not record_ids:
            return 0
        to_delete = set(record_ids)
        kept: list[VectorRecord] = [r for r in self._records if r.record_id not in to_delete]
        removed = len(self._records) - len(kept)
        if removed == 0:
            return 0
        self._records = kept
        self._id_to_index = {r.record_id: idx for idx, r in enumerate(self._records)}
        if self._records:
            self._matrix = np.vstack([r.embedding for r in self._records]).astype(np.float32)
        else:
            self._matrix = None
            self._dimension = None
        return removed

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
        metadata_filter: Mapping[str, Any] | Any = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        validate_filter(metadata_filter)
        if self._matrix is None or not self._records:
            return []

        search_k = len(self._records) if score_threshold is not None else top_k
        if metadata_filter is not None:
            eligible_indices = [
                idx
                for idx, rec in enumerate(self._records)
                if matches_filter(rec.chunk.metadata, metadata_filter, validate=False)
            ]
            if not eligible_indices:
                return []
            sub_matrix = self._matrix[eligible_indices]
            ranked_local = top_k_search(
                query_embedding,
                sub_matrix,
                k=len(eligible_indices) if score_threshold is not None else top_k,
                metric=metric,
            )
            ranked = [(eligible_indices[local_idx], score) for local_idx, score in ranked_local]
        else:
            ranked = top_k_search(query_embedding, self._matrix, k=search_k, metric=metric)

        metric_key = metric.strip().lower()
        results: list[VectorSearchResult] = []
        for row_idx, score in ranked:
            if score_threshold is not None:
                if metric_key == "euclidean" and score > score_threshold:
                    continue
                if metric_key in {"cosine", "dot"} and score < score_threshold:
                    continue
            record = self._records[row_idx]
            results.append(
                VectorSearchResult(
                    chunk=record.chunk,
                    score=score,
                    metric=metric_key,
                    rank=len(results) + 1,
                    metadata=dict(record.chunk.metadata),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def search_batch(
        self,
        query_embeddings: NDArray[np.float32],
        *,
        top_k: int = 3,
        metric: str = "cosine",
        metadata_filter: Mapping[str, Any] | Any = None,
        score_threshold: float | None = None,
    ) -> list[list[VectorSearchResult]]:
        """Vectorized batch search over the contiguous in-memory matrix."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        validate_filter(metadata_filter)
        q_arr = np.asarray(query_embeddings, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)
        if self._matrix is None or not self._records:
            return [[] for _ in range(q_arr.shape[0])]

        search_k = len(self._records) if score_threshold is not None else top_k
        if metadata_filter is not None:
            eligible_indices = [
                idx
                for idx, rec in enumerate(self._records)
                if matches_filter(rec.chunk.metadata, metadata_filter, validate=False)
            ]
            if not eligible_indices:
                return [[] for _ in range(q_arr.shape[0])]
            sub_matrix = self._matrix[eligible_indices]
            batch_ranked = batch_top_k_search(
                q_arr,
                sub_matrix,
                k=len(eligible_indices) if score_threshold is not None else top_k,
                metric=metric,
            )
            mapped_batch = [
                [(eligible_indices[local_idx], score) for local_idx, score in ranked]
                for ranked in batch_ranked
            ]
        else:
            mapped_batch = batch_top_k_search(q_arr, self._matrix, k=search_k, metric=metric)

        metric_key = metric.strip().lower()
        all_results: list[list[VectorSearchResult]] = []
        for ranked in mapped_batch:
            q_results: list[VectorSearchResult] = []
            for row_idx, score in ranked:
                if score_threshold is not None:
                    if metric_key == "euclidean" and score > score_threshold:
                        continue
                    if metric_key in {"cosine", "dot"} and score < score_threshold:
                        continue
                record = self._records[row_idx]
                q_results.append(
                    VectorSearchResult(
                        chunk=record.chunk,
                        score=score,
                        metric=metric_key,
                        rank=len(q_results) + 1,
                        metadata=dict(record.chunk.metadata),
                    )
                )
                if len(q_results) >= top_k:
                    break
            all_results.append(q_results)
        return all_results

    def clear(self) -> None:
        self._records.clear()
        self._id_to_index.clear()
        self._matrix = None
        self._dimension = None
