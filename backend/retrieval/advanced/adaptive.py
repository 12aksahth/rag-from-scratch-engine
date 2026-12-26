"""Adaptive retrieval: query-adaptive top_k, thresholds, and cross-retriever deduplication."""

from __future__ import annotations

from collections.abc import Sequence

from backend.intelligence.models import QueryAnalysis, QueryComplexity
from backend.retrieval.filters import FilterExpression
from backend.retrieval.hybrid import HybridRetriever
from backend.vector_store.base import VectorSearchResult


def deduplicate_results(results: Sequence[VectorSearchResult]) -> list[VectorSearchResult]:
    """Deduplicate VectorSearchResults by chunk_id while keeping highest-ranked entry."""
    seen: set[str] = set()
    deduped: list[VectorSearchResult] = []
    for item in results:
        cid = item.chunk.chunk_id
        if cid in seen:
            continue
        seen.add(cid)
        deduped.append(
            VectorSearchResult(
                chunk=item.chunk,
                score=item.score,
                metric=item.metric,
                rank=len(deduped) + 1,
                metadata=dict(item.metadata),
            )
        )
    return deduped


class AdaptiveRetriever:
    """Adjusts top_k and relevance filtering based on QueryAnalysis complexity."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        *,
        base_top_k: int = 3,
        max_top_k: int = 10,
    ) -> None:
        if base_top_k <= 0 or max_top_k < base_top_k:
            raise ValueError("Require 0 < base_top_k <= max_top_k.")
        self.hybrid_retriever = hybrid_retriever
        self.base_top_k = base_top_k
        self.max_top_k = max_top_k

    def select_top_k(self, analysis: QueryAnalysis) -> int:
        """Select adaptive top_k from query complexity and ambiguity."""
        k = self.base_top_k
        if analysis.complexity == QueryComplexity.MODERATE:
            k = self.base_top_k + 2
        elif analysis.complexity == QueryComplexity.COMPLEX:
            k = self.base_top_k + 4
        if analysis.is_ambiguous:
            k += 1
        return min(k, self.max_top_k)

    def retrieve(
        self,
        query: str,
        *,
        analysis: QueryAnalysis,
        strategy: str = "rrf",
        top_k: int | None = None,
        metadata_filter: FilterExpression | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve adaptively sized candidate set with cross-retriever deduplication."""
        selected_k = top_k if top_k is not None else self.select_top_k(analysis)
        results = self.hybrid_retriever.retrieve(
            query,
            strategy=strategy,
            top_k=selected_k,
            metadata_filter=metadata_filter,
        )
        deduped = deduplicate_results(results)
        for item in deduped:
            item.metadata["adaptive_top_k"] = selected_k
        return deduped
