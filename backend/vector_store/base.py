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
    ) -> list[VectorSearchResult]:
        """Search for the top-K most relevant chunks for a query embedding."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored records."""
