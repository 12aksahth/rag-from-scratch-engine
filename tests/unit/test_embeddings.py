"""Unit tests for embedding interfaces and adapters."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.embeddings import (
    DeterministicTestEmbedder,
    EmbeddingError,
    SentenceTransformerEmbedder,
)
from backend.vector_store.math import vector_norm


def test_deterministic_test_embedder() -> None:
    embedder = DeterministicTestEmbedder(dimension=32, normalize=True)
    assert embedder.is_semantic is False
    assert embedder.dimension == 32

    v1 = embedder.embed_text("Cosine similarity and dot product")
    v2 = embedder.embed_text("Cosine similarity and dot product")
    assert v1.shape == (32,)
    assert v1.dtype == np.float32
    assert np.allclose(v1, v2)
    assert pytest.approx(1.0, abs=1e-5) == vector_norm(v1)

    batch = embedder.embed_batch(["first text", "second text"])
    assert batch.shape == (2, 32)

    with pytest.raises(EmbeddingError):
        embedder.embed_text("   ")
    with pytest.raises(EmbeddingError):
        embedder.embed_batch([])
    with pytest.raises(EmbeddingError):
        embedder.embed_text(123)  # type: ignore[arg-type]


def test_sentence_transformer_embedder_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 4
    mock_model.encode.side_effect = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    ]

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = MagicMock(return_value=mock_model)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2", normalize=True)
    assert embedder.is_semantic is True
    # Lazy-loaded: constructor should not have instantiated SentenceTransformer yet
    fake_module.SentenceTransformer.assert_not_called()  # type: ignore[attr-defined]

    single = embedder.embed_text("hello world")
    assert single.shape == (4,)
    assert embedder.dimension == 4

    batch = embedder.embed_batch(["hello", "world"])
    assert batch.shape == (2, 4)
