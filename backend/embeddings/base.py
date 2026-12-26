"""Replaceable embedding interface and validation helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


class EmbeddingError(Exception):
    """Raised when embedding generation or validation fails."""


class EmbeddingModel(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output embedding dimensionality."""

    @property
    @abstractmethod
    def is_semantic(self) -> bool:
        """Whether this embedder produces learned semantic embeddings."""

    @abstractmethod
    def embed_text(self, text: str) -> NDArray[np.float32]:
        """Generate an embedding vector for a single non-empty text."""

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Generate a 2D array (N, D) of embeddings for a sequence of non-empty texts."""

    @staticmethod
    def validate_text(text: str) -> str:
        """Ensure a single text input is a non-empty string."""
        if not isinstance(text, str):
            raise EmbeddingError(f"Expected str for embedding, got {type(text).__name__}.")
        if not text.strip():
            raise EmbeddingError("Cannot embed empty or whitespace-only text.")
        return text

    @classmethod
    def validate_batch(cls, texts: Sequence[str]) -> list[str]:
        """Ensure a batch of texts is non-empty and contains only valid strings."""
        if not texts:
            raise EmbeddingError("Cannot embed an empty batch of texts.")
        return [cls.validate_text(t) for t in texts]
