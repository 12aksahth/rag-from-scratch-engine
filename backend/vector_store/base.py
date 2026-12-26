"""Extensible vector store interface and record models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.chunking.models import Chunk


@dataclass(frozen=True)
class VectorRecord:
    """A stored chunk paired with its embedding vector."""

    chunk: Chunk
    embedding: NDArray[np.float32]
    record_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_id", self.chunk.chunk_id)


@dataclass(frozen=True)
class VectorSearchResult:
    """A ranked search result returned by a VectorStore."""

    chunk: Chunk
    score: float
    metric: str
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    """Abstract vector storage interface extensible for Phase 2 indexing/persistence."""

    @abstractmethod
    def add(self, chunks: Sequence[Chunk], embeddings: NDArray[np.float32]) -> list[str]:
        """Add chunks and their corresponding embeddings to the store."""

    @abstractmethod
    def get(self, record_id: str) -> VectorRecord | None:
        """Retrieve a single stored record by its chunk_id."""

    def get_batch(self, record_ids: Sequence[str]) -> list[VectorRecord | None]:
        """Retrieve multiple stored records by their chunk_ids."""
        return [self.get(rid) for rid in record_ids]

    def delete(self, record_ids: Sequence[str]) -> int:
        """Delete one or more records by chunk_id, returning count removed."""
        raise NotImplementedError("delete() is not implemented for this VectorStore.")

    @abstractmethod
    def list_records(self) -> list[VectorRecord]:
        """Return all stored records in insertion order."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored vector records."""

    @abstractmethod
    def search(
        self,
        query_embedding: NDArray[np.float32],
        *,
        top_k: int = 3,
        metric: str = "cosine",
        metadata_filter: Any = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        """Search for the top-K most relevant chunks for a query embedding."""

    def search_batch(
        self,
        query_embeddings: NDArray[np.float32],
        *,
        top_k: int = 3,
        metric: str = "cosine",
        metadata_filter: Any = None,
        score_threshold: float | None = None,
    ) -> list[list[VectorSearchResult]]:
        """Batch search for a 2D array of query embeddings (Q, D)."""
        q_arr = np.asarray(query_embeddings, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)
        return [
            self.search(
                q_row,
                top_k=top_k,
                metric=metric,
                metadata_filter=metadata_filter,
                score_threshold=score_threshold,
            )
            for q_row in q_arr
        ]

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored records."""
