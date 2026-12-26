"""Advanced dense retriever with batching, thresholds, and metadata filtering."""

from __future__ import annotations

from collections.abc import Sequence

from backend.embeddings.base import EmbeddingModel
from backend.retrieval.filters import FilterExpression, validate_filter
from backend.vector_store.base import VectorSearchResult, VectorStore


class AdvancedDenseRetriever:
    """Vectorized dense retriever delegating to VectorStore.search / search_batch."""

    def __init__(
        self,
        embedder: EmbeddingModel,
        vector_store: VectorStore,
        *,
        default_top_k: int = 5,
        default_metric: str = "cosine",
        default_score_threshold: float | None = None,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k must be a positive integer.")
        self.embedder = embedder
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.default_metric = default_metric.strip().lower()
        self.default_score_threshold = default_score_threshold

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        metric: str | None = None,
        score_threshold: float | None = None,
        metadata_filter: FilterExpression | None = None,
        candidate_limit: int | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve top-K chunks for a single query with optional threshold and filter."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        validate_filter(metadata_filter)

        k = top_k if top_k is not None else self.default_top_k
        if k <= 0:
            raise ValueError("top_k must be a positive integer.")
        fetch_k = max(k, candidate_limit) if candidate_limit is not None else k
        selected_metric = (metric if metric is not None else self.default_metric).strip().lower()
        threshold = score_threshold if score_threshold is not None else self.default_score_threshold

        query_vec = self.embedder.embed_text(query)
        results = self.vector_store.search(
            query_vec,
            top_k=fetch_k,
            metric=selected_metric,
            metadata_filter=metadata_filter,
            score_threshold=threshold,
        )
        return results[:k]

    def retrieve_batch(
        self,
        queries: Sequence[str],
        *,
        top_k: int | None = None,
        metric: str | None = None,
        score_threshold: float | None = None,
        metadata_filter: FilterExpression | None = None,
    ) -> list[list[VectorSearchResult]]:
        """Retrieve top-K chunks for a batch of queries via VectorStore.search_batch."""
        if not queries:
            raise ValueError("queries must not be empty.")
        for q in queries:
            if not isinstance(q, str) or not q.strip():
                raise ValueError("All queries must be non-empty strings.")
        validate_filter(metadata_filter)

        k = top_k if top_k is not None else self.default_top_k
        if k <= 0:
            raise ValueError("top_k must be a positive integer.")
        selected_metric = (metric if metric is not None else self.default_metric).strip().lower()
        threshold = score_threshold if score_threshold is not None else self.default_score_threshold

        q_matrix = self.embedder.embed_batch(queries)
        return self.vector_store.search_batch(
            q_matrix,
            top_k=k,
            metric=selected_metric,
            metadata_filter=metadata_filter,
            score_threshold=threshold,
        )
