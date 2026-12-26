"""Modular reranking architecture: score-based, weighted lexical/metadata, and cross-encoder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.retrieval.bm25 import SimpleTokenizer, Tokenizer
from backend.vector_store.base import VectorSearchResult


class RerankerError(Exception):
    """Raised when reranking configuration or model execution fails."""


@dataclass(frozen=True)
class RerankResult:
    """Reranked result preserving original rank and explainable scoring metadata."""

    result: VectorSearchResult
    original_rank: int
    new_rank: int
    original_score: float
    rerank_score: float
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_vector_search_result(self) -> VectorSearchResult:
        """Convert back to VectorSearchResult while preserving rerank metadata."""
        meta = dict(self.result.metadata)
        meta["original_rank"] = self.original_rank
        meta["original_score"] = self.original_score
        meta["rerank_explanation"] = self.explanation
        return VectorSearchResult(
            chunk=self.result.chunk,
            score=self.rerank_score,
            metric="rerank",
            rank=self.new_rank,
            metadata=meta,
        )


class BaseReranker(ABC):
    """Abstract base class for candidate rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchResult],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Rerank candidate results for `query` and return top-N RerankResult objects."""


class ScoreReranker(BaseReranker):
    """Baseline reranker sorting candidates by their retrieval score."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchResult],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n must be a positive integer.")
        if not candidates:
            return []

        scored: list[tuple[float, int, VectorSearchResult]] = []
        for idx, item in enumerate(candidates, start=1):
            orig_rank = item.rank if item.rank > 0 else idx
            sort_val = -item.score if item.metric.strip().lower() == "euclidean" else item.score
            scored.append((sort_val, orig_rank, item))

        scored.sort(key=lambda t: (-t[0], t[1], t[2].chunk.chunk_id))
        limit = len(scored) if top_n is None else min(top_n, len(scored))

        return [
            RerankResult(
                result=item,
                original_rank=orig_rank,
                new_rank=new_rank,
                original_score=item.score,
                rerank_score=float(sort_val),
                explanation={"strategy": "score_baseline", "metric": item.metric},
            )
            for new_rank, (sort_val, orig_rank, item) in enumerate(scored[:limit], start=1)
        ]


class WeightedFeatureReranker(BaseReranker):
    """Heuristic reranker combining retrieval score with query-term overlap.

    NOTE: This is an explicit heuristic feature reranker, NOT equivalent to a
    trained neural cross-encoder.
    """

    def __init__(
        self,
        *,
        retrieval_weight: float = 0.6,
        overlap_weight: float = 0.4,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if retrieval_weight < 0 or overlap_weight < 0 or (retrieval_weight + overlap_weight) <= 0:
            raise ValueError("Weights must be non-negative and sum to a positive value.")
        total = retrieval_weight + overlap_weight
        self.retrieval_weight = retrieval_weight / total
        self.overlap_weight = overlap_weight / total
        self.tokenizer = tokenizer if tokenizer is not None else SimpleTokenizer()

    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchResult],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n must be a positive integer.")
        if not candidates:
            return []

        q_tokens = set(self.tokenizer.tokenize(query))

        # Normalize retrieval scores across candidates into [0, 1]
        raw_vals = [
            -c.score if c.metric.strip().lower() == "euclidean" else float(c.score)
            for c in candidates
        ]
        min_v, max_v = min(raw_vals), max(raw_vals)
        span = max_v - min_v

        scored: list[tuple[float, int, VectorSearchResult, float, float]] = []
        for idx, (item, raw_v) in enumerate(zip(candidates, raw_vals, strict=True), start=1):
            orig_rank = item.rank if item.rank > 0 else idx
            norm_ret = 1.0 if span <= 1e-12 else (raw_v - min_v) / span
            doc_tokens = set(self.tokenizer.tokenize(item.chunk.text))
            overlap = len(q_tokens & doc_tokens) / len(q_tokens) if q_tokens else 0.0
            final = self.retrieval_weight * norm_ret + self.overlap_weight * overlap
            scored.append((final, orig_rank, item, norm_ret, overlap))

        scored.sort(key=lambda t: (-t[0], t[1], t[2].chunk.chunk_id))
        limit = len(scored) if top_n is None else min(top_n, len(scored))

        return [
            RerankResult(
                result=item,
                original_rank=orig_rank,
                new_rank=new_rank,
                original_score=item.score,
                rerank_score=final,
                explanation={
                    "strategy": "weighted_feature_heuristic",
                    "normalized_retrieval": norm_ret,
                    "token_overlap": overlap,
                    "retrieval_weight": self.retrieval_weight,
                    "overlap_weight": self.overlap_weight,
                },
            )
            for new_rank, (final, orig_rank, item, norm_ret, overlap) in enumerate(
                scored[:limit], start=1
            )
        ]


class CrossEncoderReranker(BaseReranker):
    """Optional neural cross-encoder reranker backed by sentence-transformers.CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        self.model_name = model_name.strip()
        self.device = device
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device=self.device)
            except Exception as exc:
                raise RerankerError(
                    f"Failed to load CrossEncoder model {self.model_name!r}: {exc}"
                ) from exc
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchResult],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n must be a positive integer.")
        if not candidates:
            return []

        model = self._get_model()
        pairs = [(query, item.chunk.text) for item in candidates]
        try:
            raw_scores = model.predict(pairs)
        except Exception as exc:
            raise RerankerError(f"CrossEncoder prediction failed: {exc}") from exc

        scored = [
            (
                float(score),
                item.rank if item.rank > 0 else idx,
                item,
            )
            for idx, (item, score) in enumerate(zip(candidates, raw_scores, strict=True), start=1)
        ]
        scored.sort(key=lambda t: (-t[0], t[1], t[2].chunk.chunk_id))
        limit = len(scored) if top_n is None else min(top_n, len(scored))

        return [
            RerankResult(
                result=item,
                original_rank=orig_rank,
                new_rank=new_rank,
                original_score=item.score,
                rerank_score=ce_score,
                explanation={"strategy": "cross_encoder", "model": self.model_name},
            )
            for new_rank, (ce_score, orig_rank, item) in enumerate(scored[:limit], start=1)
        ]
