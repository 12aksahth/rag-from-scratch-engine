"""Sentence Transformers embedding adapter for semantic embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.embeddings.base import EmbeddingError, EmbeddingModel


class SentenceTransformerEmbedder(EmbeddingModel):
    """Semantic embedding adapter backed by sentence-transformers.

    The underlying model is loaded lazily on first use so constructing this
    adapter or running offline tests without calling it does not trigger
    network downloads.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        normalize: bool = True,
        device: str | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        self._model_name = model_name.strip()
        self._normalize = normalize
        self._device = device
        self._model: Any = None
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_semantic(self) -> bool:
        return True

    @property
    def dimension(self) -> int:
        model = self._get_model()
        if self._dimension is None:
            dim = model.get_sentence_embedding_dimension()
            if dim is None:
                raise EmbeddingError(
                    f"Model {self._model_name!r} did not report an embedding dimension."
                )
            self._dimension = int(dim)
        return self._dimension

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._model_name, device=self._device)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load SentenceTransformer model {self._model_name!r}: {exc}"
                ) from exc
        return self._model

    def embed_text(self, text: str) -> NDArray[np.float32]:
        validated = self.validate_text(text)
        model = self._get_model()
        try:
            vector = model.encode(
                validated,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to embed text: {exc}") from exc
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        self._dimension = arr.shape[0]
        return arr

    def embed_batch(self, texts: Sequence[str]) -> NDArray[np.float32]:
        validated = self.validate_batch(texts)
        model = self._get_model()
        try:
            matrix = model.encode(
                validated,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to embed batch: {exc}") from exc
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self._dimension = arr.shape[1]
        return arr
