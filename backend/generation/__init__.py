"""Configurable generation interfaces, retry/fallback policies, and adapters."""

from backend.generation.base import GenerationError, GenerationResult, LLMGenerator
from backend.generation.deterministic import DeterministicDevGenerator
from backend.generation.fallback import FallbackGenerator
from backend.generation.local import DeterministicLocalGenerator, LocalModelAdapter
from backend.generation.models import (
    GenerationMetadata,
    MalformedProviderResponseError,
    ProviderAuthenticationError,
    ProviderCapabilities,
    ProviderPricing,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetryPolicy,
    StreamChunk,
    StructuredOutputError,
    TokenUsage,
)
from backend.generation.openai_compatible import OpenAICompatibleGenerator
from backend.generation.retry import execute_with_retry
from backend.generation.streaming import stream_generate
from backend.generation.structured_output import StructuredOutputValidator, generate_structured

__all__ = [
    "DeterministicDevGenerator",
    "DeterministicLocalGenerator",
    "FallbackGenerator",
    "GenerationError",
    "GenerationMetadata",
    "GenerationResult",
    "LLMGenerator",
    "LocalModelAdapter",
    "MalformedProviderResponseError",
    "OpenAICompatibleGenerator",
    "ProviderAuthenticationError",
    "ProviderCapabilities",
    "ProviderPricing",
    "ProviderRateLimitError",
    "ProviderTimeoutError",
    "RetryPolicy",
    "StreamChunk",
    "StructuredOutputError",
    "StructuredOutputValidator",
    "TokenUsage",
    "execute_with_retry",
    "generate_structured",
    "stream_generate",
]
