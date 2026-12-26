"""Base generation interface and response models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.vector_store.base import VectorSearchResult


class GenerationError(Exception):
    """Raised when answer generation fails or is misconfigured."""


@dataclass(frozen=True)
class GenerationResult:
    """Output returned by an LLMGenerator implementation."""

    answer: str
    provider: str
    model: str
    is_live_llm: bool
    notice: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class LLMGenerator(ABC):
    """Abstract interface for grounded answer generation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the generation provider."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the generation model."""

    @property
    @abstractmethod
    def is_live_llm(self) -> bool:
        """Whether this generator calls a live LLM rather than a dev adapter."""

    @abstractmethod
    def generate(
        self,
        query: str,
        context: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
    ) -> GenerationResult:
        """Generate an answer grounded in the provided context."""
