"""Typed models and normalized errors for the Phase 4 Generation Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.generation.base import GenerationError


class ProviderAuthenticationError(GenerationError):
    """Raised when an LLM provider rejects credentials (HTTP 401/403)."""


class ProviderRateLimitError(GenerationError):
    """Raised when an LLM provider throttles requests (HTTP 429)."""


class ProviderTimeoutError(GenerationError):
    """Raised when an LLM provider request exceeds its configured timeout."""


class MalformedProviderResponseError(GenerationError):
    """Raised when a provider returns invalid JSON or unexpected payload structure."""


class StructuredOutputError(GenerationError):
    """Raised when structured JSON generation fails schema validation after retries."""


@dataclass(frozen=True)
class ProviderCapabilities:
    """Declares what features a generation provider supports."""

    supports_streaming: bool = False
    supports_structured_output: bool = False
    supports_async: bool = False
    max_context_tokens: int | None = None


@dataclass(frozen=True)
class TokenUsage:
    """Explicit token counts reported by a provider (never fabricated)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ProviderPricing:
    """Explicit per-1K-token pricing configuration supplied by the user."""

    prompt_cost_per_1k: float
    completion_cost_per_1k: float
    currency: str = "USD"

    def __post_init__(self) -> None:
        if self.prompt_cost_per_1k < 0 or self.completion_cost_per_1k < 0:
            raise ValueError("Pricing rates must be non-negative.")


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff with jitter for provider calls."""

    max_retries: int = 2
    base_delay_seconds: float = 0.05
    max_delay_seconds: float = 2.0
    jitter_ratio: float = 0.2
    seed: int | None = 42

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if self.base_delay_seconds < 0 or self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("Invalid delay bounds in RetryPolicy.")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be in [0.0, 1.0].")


@dataclass(frozen=True)
class GenerationMetadata:
    """Operational telemetry captured for a generation call."""

    provider: str
    model: str
    latency_ms: float
    retry_count: int = 0
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None
    request_id: str | None = None
    estimated_cost: float | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamChunk:
    """Single chunk emitted during streaming generation."""

    text: str
    index: int
    is_final: bool = False
    finish_reason: str | None = None
