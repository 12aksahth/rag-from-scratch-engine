"""Deterministic, offline-safe embedding adapter for unit and integration tests ONLY.

WARNING: This embedder uses token hashing rather than a neural language model.
It is NOT a semantic embedding model and must never be presented as production
semantic search quality. Use SentenceTransformerEmbedder for semantic embeddings.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from backend.embeddings.base import EmbeddingModel
from backend.vector_store.math import normalize_vector

_TOKEN_RE = re.compile(r"\w+")


class DeterministicTestEmbedder(EmbeddingModel):
    """Lightweight deterministic bag-of-hashed-tokens embedder for tests."""

    def __init__(self, dimension: int = 64, *, normalize: bool = True) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be a positive integer.")
        self._dimension = dimension
        self._normalize = normalize

    @property
    def model_name(self) -> str:
        return f"deterministic-test-hash-{self._dimension}d"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_semantic(self) -> bool:
        return False

    def _hash_encode(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = [text.lower()]

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        if self._normalize:
            normed = normalize_vector(vec)
            return normed.astype(np.float32)
        return vec

    def embed_text(self, text: str) -> NDArray[np.float32]:
        validated = self.validate_text(text)
        return self._hash_encode(validated)

    def embed_batch(self, texts: Sequence[str]) -> NDArray[np.float32]:
        validated = self.validate_batch(texts)
        vectors = [self._hash_encode(t) for t in validated]
        return np.vstack(vectors).astype(np.float32)
