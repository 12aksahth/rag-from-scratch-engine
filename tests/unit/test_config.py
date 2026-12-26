"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config.settings import RAGSettings, load_settings


def test_default_settings_valid() -> None:
    settings = RAGSettings()
    assert settings.chunk_strategy == "recursive"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50
    assert settings.top_k == 3
    assert settings.similarity_metric == "cosine"
    assert settings.max_file_size_bytes == 25 * 1024 * 1024


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embedding_provider": "unknown"},
        {"chunk_strategy": "semantic"},
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"top_k": 0},
        {"similarity_metric": "manhattan"},
        {"llm_provider": "unknown"},
        {"llm_temperature": 2.5},
        {"llm_max_tokens": 0},
        {"max_file_size_mb": 0},
        {"retrieval_strategy": "bm25_only"},
        {"rerank_strategy": "neural"},
        {"rrf_k": 0},
        {"bm25_k1": -0.1},
        {"bm25_b": -0.01},
        {"bm25_b": 1.01},
        {"dense_weight": float("nan")},
        {"sparse_weight": float("inf")},
        {"dense_weight": 0.0, "sparse_weight": 0.0},
        {"bm25_k1": float("nan")},
        {"bm25_b": float("inf")},
    ],
)
def test_invalid_settings_raise_value_error(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RAGSettings(**kwargs)  # type: ignore[arg-type]


def test_valid_phase2_boundary_settings() -> None:
    s_min = RAGSettings(
        retrieval_strategy="rrf",
        rerank_strategy="weighted",
        rrf_k=1,
        bm25_k1=0.0,
        bm25_b=0.0,
    )
    assert s_min.rrf_k == 1
    assert s_min.bm25_k1 == 0.0
    assert s_min.bm25_b == 0.0

    s_max = RAGSettings(
        retrieval_strategy="hybrid_weighted",
        rerank_strategy="score",
        bm25_b=1.0,
    )
    assert s_max.bm25_b == 1.0


def test_load_settings_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EMBEDDING_PROVIDER=deterministic\n"
        "CHUNK_STRATEGY=fixed\n"
        "CHUNK_SIZE=256\n"
        "CHUNK_OVERLAP=32\n"
        "TOP_K=5\n"
        "SIMILARITY_METRIC=euclidean\n"
        "LLM_PROVIDER=deterministic\n",
        encoding="utf-8",
    )
    for key in [
        "EMBEDDING_PROVIDER",
        "CHUNK_STRATEGY",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "TOP_K",
        "SIMILARITY_METRIC",
        "LLM_PROVIDER",
    ]:
        monkeypatch.delenv(key, raising=False)

    settings = load_settings(env_file=env_file)
    assert settings.embedding_provider == "deterministic"
    assert settings.chunk_strategy == "fixed"
    assert settings.chunk_size == 256
    assert settings.chunk_overlap == 32
    assert settings.top_k == 5
    assert settings.similarity_metric == "euclidean"
