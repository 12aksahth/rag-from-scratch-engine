"""OpenAI-compatible HTTP generation adapter for live LLM providers."""

from __future__ import annotations

import time
from collections.abc import Sequence

import httpx

from backend.generation.base import GenerationError, GenerationResult, LLMGenerator
from backend.generation.models import (
    MalformedProviderResponseError,
    ProviderAuthenticationError,
    ProviderCapabilities,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetryPolicy,
)
from backend.generation.retry import execute_with_retry
from backend.vector_store.base import VectorSearchResult

_SYSTEM_PROMPT = (
    "You are a grounded RAG assistant. Answer the user's question using ONLY the "
    "provided context. Cite sources inline using [Source N] notation. If the "
    "context does not contain enough information, explicitly state that."
)


class OpenAICompatibleGenerator(LLMGenerator):
    """Live LLM generator using an OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 512,
        timeout_seconds: float = 30.0,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise GenerationError("OpenAICompatibleGenerator requires a non-empty LLM_API_KEY.")
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy(max_retries=0)
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_streaming=False,
            supports_structured_output=True,
            supports_async=False,
        )

    @property
    def provider_name(self) -> str:
        return "openai-compatible"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_live_llm(self) -> bool:
        return True

    def generate(
        self,
        query: str,
        context: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
    ) -> GenerationResult:
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        user_prompt = (
            f"Context:\n{context if context.strip() else '(No context retrieved)'}\n\n"
            f"Question: {query.strip()}"
        )
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"

        def _call_once() -> dict[str, object]:
            try:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    response = client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    parsed = response.json()
                    if not isinstance(parsed, dict):
                        raise MalformedProviderResponseError("Response root must be a JSON object.")
                    return parsed
            except httpx.TimeoutException as exc:
                raise ProviderTimeoutError(f"LLM API request timed out: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (401, 403):
                    raise ProviderAuthenticationError(
                        f"LLM provider authentication failed (HTTP {status})."
                    ) from exc
                if status == 429:
                    raise ProviderRateLimitError(
                        "LLM provider rate limit exceeded (HTTP 429)."
                    ) from exc
                raise GenerationError(f"LLM API HTTP error {status}.") from exc
            except httpx.HTTPError as exc:
                raise GenerationError(f"LLM API request failed: {exc}") from exc
            except ValueError as exc:
                raise MalformedProviderResponseError(
                    f"Invalid JSON response from LLM API: {exc}"
                ) from exc

        t0 = time.perf_counter()
        data, retry_count = execute_with_retry(_call_once, policy=self._retry_policy)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        try:
            choices = data["choices"]
            content = choices[0]["message"]["content"]  # type: ignore[index]
            finish_reason = choices[0].get("finish_reason")  # type: ignore[index,union-attr]
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise MalformedProviderResponseError(
                f"Unexpected LLM API response structure: {data!r}"
            ) from exc

        return GenerationResult(
            answer=str(content).strip(),
            provider=self.provider_name,
            model=self._model,
            is_live_llm=True,
            metadata={
                "usage": data.get("usage", {}),
                "latency_ms": latency_ms,
                "retry_count": retry_count,
                "finish_reason": finish_reason,
                "request_id": data.get("id"),
            },
        )
