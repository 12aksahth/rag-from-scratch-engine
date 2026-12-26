"""Fallback generation wrapper across primary and backup LLMGenerator providers."""

from __future__ import annotations

from collections.abc import Sequence

from backend.generation.base import GenerationError, GenerationResult, LLMGenerator
from backend.vector_store.base import VectorSearchResult


class FallbackGenerator(LLMGenerator):
    """Tries an ordered sequence of generators, falling back on GenerationError."""

    def __init__(self, generators: Sequence[LLMGenerator]) -> None:
        if not generators:
            raise ValueError("FallbackGenerator requires at least one generator.")
        self._generators = list(generators)

    @property
    def provider_name(self) -> str:
        return f"fallback({self._generators[0].provider_name})"

    @property
    def model_name(self) -> str:
        return self._generators[0].model_name

    @property
    def is_live_llm(self) -> bool:
        return any(g.is_live_llm for g in self._generators)

    def generate(
        self,
        query: str,
        context: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
    ) -> GenerationResult:
        errors: list[str] = []
        for idx, gen in enumerate(self._generators):
            try:
                res = gen.generate(query, context, retrieved_results=retrieved_results)
                if idx > 0:
                    meta = dict(res.metadata)
                    meta["fallback_used"] = True
                    meta["fallback_index"] = idx
                    meta["prior_errors"] = errors
                    return GenerationResult(
                        answer=res.answer,
                        provider=res.provider,
                        model=res.model,
                        is_live_llm=res.is_live_llm,
                        notice=res.notice,
                        metadata=meta,
                    )
                return res
            except GenerationError as exc:
                errors.append(f"{gen.provider_name}: {exc}")

        raise GenerationError("All configured generation providers failed: " + "; ".join(errors))
