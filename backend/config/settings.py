"""Environment-backed settings with strict validation for Phase 1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

VALID_CHUNK_STRATEGIES = frozenset({"fixed", "overlapping", "recursive"})
VALID_SIMILARITY_METRICS = frozenset({"cosine", "euclidean"})
VALID_EMBEDDING_PROVIDERS = frozenset({"deterministic", "sentence-transformers"})
VALID_LLM_PROVIDERS = frozenset({"deterministic", "openai-compatible"})


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean configuration value: {value!r}")


@dataclass(frozen=True)
class RAGSettings:
    """Validated runtime configuration for the Phase 1 RAG engine."""

    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_normalize: bool = True

    chunk_strategy: str = "recursive"
    chunk_size: int = 500
    chunk_overlap: int = 50

    top_k: int = 3
    similarity_metric: str = "cosine"

    llm_provider: str = "deterministic"
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 512

    max_file_size_mb: float = 25.0

    def __post_init__(self) -> None:
        if self.embedding_provider not in VALID_EMBEDDING_PROVIDERS:
            raise ValueError(
                f"Unsupported embedding_provider {self.embedding_provider!r}. "
                f"Expected one of {sorted(VALID_EMBEDDING_PROVIDERS)}."
            )
        if self.chunk_strategy not in VALID_CHUNK_STRATEGIES:
            raise ValueError(
                f"Unsupported chunk_strategy {self.chunk_strategy!r}. "
                f"Expected one of {sorted(VALID_CHUNK_STRATEGIES)}."
            )
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        if self.top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if self.similarity_metric not in VALID_SIMILARITY_METRICS:
            raise ValueError(
                f"Unsupported similarity_metric {self.similarity_metric!r}. "
                f"Expected one of {sorted(VALID_SIMILARITY_METRICS)}."
            )
        if self.llm_provider not in VALID_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported llm_provider {self.llm_provider!r}. "
                f"Expected one of {sorted(VALID_LLM_PROVIDERS)}."
            )
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ValueError("llm_temperature must be between 0.0 and 2.0.")
        if self.llm_max_tokens <= 0:
            raise ValueError("llm_max_tokens must be a positive integer.")
        if self.max_file_size_mb <= 0:
            raise ValueError("max_file_size_mb must be positive.")

    @property
    def max_file_size_bytes(self) -> int:
        """Return the maximum allowed document size in bytes."""
        return int(self.max_file_size_mb * 1024 * 1024)


def load_settings(env_file: str | Path | None = None) -> RAGSettings:
    """Load and validate RAGSettings from environment variables and optional .env file."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("LLM_API_KEY", "").strip() or None

    return RAGSettings(
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "sentence-transformers").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        embedding_normalize=_parse_bool(os.getenv("EMBEDDING_NORMALIZE"), True),
        chunk_strategy=os.getenv("CHUNK_STRATEGY", "recursive").strip().lower(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
        top_k=int(os.getenv("TOP_K", "3")),
        similarity_metric=os.getenv("SIMILARITY_METRIC", "cosine").strip().lower(),
        llm_provider=os.getenv("LLM_PROVIDER", "deterministic").strip().lower(),
        llm_api_key=api_key,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        max_file_size_mb=float(os.getenv("MAX_FILE_SIZE_MB", "25")),
    )
