"""Deterministic development generator for offline testing and unconfigured setups.

This adapter NEVER pretends to be an LLM. It explicitly informs the user that
no live LLM provider is configured and returns a deterministic, traceable
summary of the retrieved grounded context.
"""

from __future__ import annotations

from collections.abc import Sequence

from backend.generation.base import GenerationResult, LLMGenerator
from backend.vector_store.base import VectorSearchResult


class DeterministicDevGenerator(LLMGenerator):
    """Offline development adapter that formats retrieved evidence without an LLM."""

    DEFAULT_NOTICE = (
        "No live LLM provider is configured (LLM_PROVIDER=deterministic). "
        "This response was produced by the deterministic development adapter "
        "from retrieved context only. Set LLM_PROVIDER=openai-compatible and "
        "LLM_API_KEY in .env to enable live LLM generation."
    )

    @property
    def provider_name(self) -> str:
        return "deterministic-dev-adapter"

    @property
    def model_name(self) -> str:
        return "offline-context-echo"

    @property
    def is_live_llm(self) -> bool:
        return False

    def generate(
        self,
        query: str,
        context: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
    ) -> GenerationResult:
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not context.strip() or not retrieved_results:
            answer = (
                f"[{self.provider_name}] No relevant context was retrieved for query: "
                f"{query.strip()!r}.\n{self.DEFAULT_NOTICE}"
            )
            return GenerationResult(
                answer=answer,
                provider=self.provider_name,
                model=self.model_name,
                is_live_llm=False,
                notice=self.DEFAULT_NOTICE,
            )

        evidence_lines: list[str] = []
        for item in retrieved_results:
            meta = item.chunk.metadata
            filename = meta.get("filename", "unknown")
            page = meta.get("page_number")
            page_part = f" p.{page}" if page is not None else ""
            snippet = " ".join(item.chunk.text.split())
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            evidence_lines.append(
                f"- [Source {item.rank}: {filename}{page_part} | {item.chunk.chunk_id} | "
                f"{item.metric}={item.score:.4f}] {snippet}"
            )

        answer = (
            f"[{self.provider_name}] Offline grounded context summary for query: "
            f"{query.strip()!r}\n" + "\n".join(evidence_lines) + f"\n\nNote: {self.DEFAULT_NOTICE}"
        )
        return GenerationResult(
            answer=answer,
            provider=self.provider_name,
            model=self.model_name,
            is_live_llm=False,
            notice=self.DEFAULT_NOTICE,
        )
