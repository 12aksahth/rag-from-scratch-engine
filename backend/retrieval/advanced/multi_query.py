"""Multi-query retrieval executing bounded formulations and fusing results."""

from __future__ import annotations

from collections.abc import Sequence

from backend.retrieval.filters import FilterExpression
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid import HybridRetriever
from backend.vector_store.base import VectorSearchResult


class MultiQueryRetriever:
    """Executes multiple query formulations with bounded fan-out and RRF deduplication."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        max_queries: int = 4,
        rrf_k: int = 60,
    ) -> None:
        if max_queries <= 0:
            raise ValueError("max_queries must be a positive integer.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        self.retriever = retriever
        self.max_queries = max_queries
        self.rrf_k = rrf_k

    def retrieve(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 5,
        per_query_k: int | None = None,
        strategy: str = "rrf",
        metadata_filter: FilterExpression | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve for each unique query up to `max_queries` and fuse via RRF."""
        if not queries:
            raise ValueError("queries must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        unique_queries: list[str] = []
        seen: set[str] = set()
        for q in queries:
            if not isinstance(q, str) or not q.strip():
                continue
            key = q.strip().lower()
            if key not in seen:
                seen.add(key)
                unique_queries.append(q.strip())
            if len(unique_queries) >= self.max_queries:
                break

        if not unique_queries:
            raise ValueError("No valid non-empty queries provided.")

        fetch_k = per_query_k if per_query_k is not None else max(top_k, 5)
        ranked_lists: list[list[VectorSearchResult]] = []
        for q in unique_queries:
            res = self.retriever.retrieve(
                q,
                strategy=strategy,
                top_k=fetch_k,
                metadata_filter=metadata_filter,
            )
            if res:
                ranked_lists.append(res)

        if not ranked_lists:
            return []

        fused = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, top_k=top_k)
        for item in fused:
            item.metadata["multi_query_count"] = len(unique_queries)
            item.metadata["query_formulations"] = unique_queries
        return fused
