"""OpenAI-compatible HTTP generation adapter for live LLM providers."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from backend.generation.base import GenerationError, GenerationResult, LLMGenerator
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
    ) -> None:
        if not api_key or not api_key.strip():
            raise GenerationError("OpenAICompatibleGenerator requires a non-empty LLM_API_KEY.")
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds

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

        try:
            with httpx.Client(timeout=self._timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise GenerationError(f"LLM API request failed: {exc}") from exc
        except ValueError as exc:
            raise GenerationError(f"Invalid JSON response from LLM API: {exc}") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError(f"Unexpected LLM API response structure: {data!r}") from exc

        return GenerationResult(
            answer=str(content).strip(),
            provider=self.provider_name,
            model=self._model,
            is_live_llm=True,
            metadata={"usage": data.get("usage", {})},
        )
