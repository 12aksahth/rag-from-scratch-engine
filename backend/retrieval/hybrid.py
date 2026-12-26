"""Hybrid retrieval engine combining dense semantic and sparse BM25 retrieval."""

from __future__ import annotations

import math

from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.dense import AdvancedDenseRetriever
from backend.retrieval.filters import FilterExpression, validate_filter
from backend.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion
from backend.vector_store.base import VectorSearchResult

VALID_RETRIEVAL_STRATEGIES = frozenset({"dense", "sparse", "hybrid_weighted", "rrf"})


class HybridRetriever:
    """Configurable retriever supporting dense, sparse, weighted hybrid, and RRF."""

    def __init__(
        self,
        *,
        dense_retriever: AdvancedDenseRetriever,
        sparse_retriever: BM25Retriever,
        default_strategy: str = "rrf",
        default_top_k: int = 5,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        rrf_k: int = 60,
        candidate_multiplier: int = 2,
    ) -> None:
        strategy_key = default_strategy.strip().lower()
        if strategy_key not in VALID_RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"Unsupported retrieval strategy {default_strategy!r}. "
                f"Expected one of {sorted(VALID_RETRIEVAL_STRATEGIES)}."
            )
        if default_top_k <= 0:
            raise ValueError("default_top_k must be a positive integer.")
        self._validate_weights(dense_weight, sparse_weight)
        self._validate_rrf_k(rrf_k)
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be a positive integer.")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.default_strategy = strategy_key
        self.default_top_k = default_top_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    @staticmethod
    def _validate_weights(dense_weight: float, sparse_weight: float) -> None:
        if (
            isinstance(dense_weight, bool)
            or isinstance(sparse_weight, bool)
            or not math.isfinite(dense_weight)
            or not math.isfinite(sparse_weight)
        ):
            raise ValueError("dense_weight and sparse_weight must be finite numbers.")
        if dense_weight < 0 or sparse_weight < 0 or (dense_weight + sparse_weight) <= 0:
            raise ValueError(
                "dense_weight and sparse_weight must be non-negative with positive sum."
            )

    @staticmethod
    def _validate_rrf_k(rrf_k: int) -> None:
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")

    def retrieve(
        self,
        query: str,
        *,
        strategy: str | None = None,
        top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        dense_metric: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rrf_k: int | None = None,
        metadata_filter: FilterExpression | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve ranked chunks using the selected retrieval strategy."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        validate_filter(metadata_filter)

        selected = (strategy if strategy is not None else self.default_strategy).strip().lower()
        if selected not in VALID_RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"Unsupported retrieval strategy {selected!r}. "
                f"Expected one of {sorted(VALID_RETRIEVAL_STRATEGIES)}."
            )

        k = top_k if top_k is not None else self.default_top_k
        if k <= 0:
            raise ValueError("top_k must be a positive integer.")

        dw = dense_weight if dense_weight is not None else self.dense_weight
        sw = sparse_weight if sparse_weight is not None else self.sparse_weight
        resolved_rrf_k = rrf_k if rrf_k is not None else self.rrf_k
        self._validate_weights(dw, sw)
        self._validate_rrf_k(resolved_rrf_k)
        if dense_top_k is not None and dense_top_k <= 0:
            raise ValueError("dense_top_k must be a positive integer.")
        if sparse_top_k is not None and sparse_top_k <= 0:
            raise ValueError("sparse_top_k must be a positive integer.")

        if selected == "dense":
            return self.dense_retriever.retrieve(
                query,
                top_k=k,
                metric=dense_metric,
                metadata_filter=metadata_filter,
            )

        if selected == "sparse":
            return self.sparse_retriever.retrieve(
                query,
                top_k=k,
                metadata_filter=metadata_filter,
            )

        d_k = dense_top_k if dense_top_k is not None else k * self.candidate_multiplier
        s_k = sparse_top_k if sparse_top_k is not None else k * self.candidate_multiplier

        dense_results = self.dense_retriever.retrieve(
            query,
            top_k=d_k,
            metric=dense_metric,
            metadata_filter=metadata_filter,
        )
        sparse_results = self.sparse_retriever.retrieve(
            query,
            top_k=s_k,
            metadata_filter=metadata_filter,
        )

        if selected == "rrf":
            return reciprocal_rank_fusion(
                [dense_results, sparse_results],
                k=resolved_rrf_k,
                top_k=k,
            )

        return weighted_score_fusion(
            [dense_results, sparse_results],
            weights=[dw, sw],
            top_k=k,
        )
