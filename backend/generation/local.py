"""Local model adapter interface and deterministic offline test adapter.

Integration Note:
    Real local inference backends (e.g., llama-cpp-python, Ollama HTTP API,
    or HuggingFace transformers pipeline) can subclass `LocalModelAdapter`
    and implement `_infer(prompt, max_tokens, temperature)`.
"""

from __future__ import annotations

import time
from abc import abstractmethod
from collections.abc import Sequence

from backend.generation.base import GenerationResult, LLMGenerator
from backend.generation.models import ProviderCapabilities
from backend.vector_store.base import VectorSearchResult


class LocalModelAdapter(LLMGenerator):
    """Abstract adapter for local/on-device LLM inference backends."""

    def __init__(
        self,
        *,
        model_name: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be non-empty.")
        self._model_name = model_name.strip()
        self._max_tokens = max_tokens
        self._temperature = temperature

    @property
    def provider_name(self) -> str:
        return "local-model-adapter"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_streaming=False,
            supports_structured_output=False,
            supports_async=False,
        )

    @abstractmethod
    def _infer(self, prompt: str, *, max_tokens: int, temperature: float) -> str:
        """Execute local inference on `prompt`."""

    def generate(
        self,
        query: str,
        context: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
    ) -> GenerationResult:
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        t0 = time.perf_counter()
        prompt = f"Context:\n{context}\n\nQuestion: {query.strip()}"
        output = self._infer(prompt, max_tokens=self._max_tokens, temperature=self._temperature)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            answer=output.strip(),
            provider=self.provider_name,
            model=self._model_name,
            is_live_llm=self.is_live_llm,
            metadata={"latency_ms": latency_ms},
        )


class DeterministicLocalGenerator(LocalModelAdapter):
    """Deterministic offline local adapter for tests (does not load weights)."""

    def __init__(self, model_name: str = "deterministic-local-mock") -> None:
        super().__init__(model_name=model_name)

    @property
    def is_live_llm(self) -> bool:
        return False

    def _infer(self, prompt: str, *, max_tokens: int, temperature: float) -> str:
        # Echo grounded context lines deterministically without claiming to be an LLM
        lines = [line.strip() for line in prompt.splitlines() if line.strip().startswith("[Source")]
        if lines:
            return f"[local-mock] Grounded summary referencing {lines[0][:80]}"
        return "[local-mock] No source context provided."
