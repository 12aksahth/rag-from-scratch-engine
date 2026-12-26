"""Retrieval evaluation metrics implemented from scratch.

Conventions:
- Ranks are 1-indexed (i = 1, 2, ..., K).
- DCG@K uses the standard exponential gain formula:
      DCG@K = sum_{i=1}^{min(K, len(retrieved))} (2^{rel_i} - 1) / log2(i + 1)
  For binary relevance (rel in {0, 1}), 2^{rel} - 1 == rel.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be a positive integer.")


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str] | Sequence[str],
    k: int,
) -> float:
    """Compute Precision@K = |retrieved[:k] & relevant| / k."""
    _validate_k(k)
    rel_set = set(relevant_ids)
    if not retrieved_ids or not rel_set:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / k


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str] | Sequence[str],
    k: int,
) -> float:
    """Compute Recall@K = |retrieved[:k] & relevant| / |relevant|."""
    _validate_k(k)
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / len(rel_set)


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str] | Sequence[str],
    k: int,
) -> float:
    """Return 1.0 if at least one relevant document appears in top-K, else 0.0."""
    _validate_k(k)
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    return 1.0 if any(doc_id in rel_set for doc_id in top_k) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str] | Sequence[str],
) -> float:
    """Compute Reciprocal Rank = 1 / rank_of_first_relevant (or 0.0 if none found)."""
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    for rank, doc_id in enumerate(_dedupe_preserve_order(retrieved_ids), start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    retrieved_lists: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str] | frozenset[str] | Sequence[str]],
) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a list of queries."""
    if len(retrieved_lists) != len(relevant_sets):
        raise ValueError("retrieved_lists and relevant_sets must have the same length.")
    if not retrieved_lists:
        return 0.0
    total = sum(
        reciprocal_rank(ret, rel) for ret, rel in zip(retrieved_lists, relevant_sets, strict=True)
    )
    return total / len(retrieved_lists)


def average_precision(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str] | Sequence[str],
) -> float:
    """Compute Average Precision (AP) for a single query's ranked list."""
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_ids)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(deduped, start=1):
        if doc_id in rel_set:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(rel_set)


def mean_average_precision(
    retrieved_lists: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str] | frozenset[str] | Sequence[str]],
) -> float:
    """Compute Mean Average Precision (MAP) across queries."""
    if len(retrieved_lists) != len(relevant_sets):
        raise ValueError("retrieved_lists and relevant_sets must have the same length.")
    if not retrieved_lists:
        return 0.0
    total = sum(
        average_precision(ret, rel) for ret, rel in zip(retrieved_lists, relevant_sets, strict=True)
    )
    return total / len(retrieved_lists)


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain at K."""
    _validate_k(k)
    if not retrieved_ids or not relevance_grades:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(deduped, start=1):
        rel = float(relevance_grades.get(doc_id, 0.0))
        if rel < 0.0:
            raise ValueError(f"Relevance grade for {doc_id!r} must be non-negative, got {rel}.")
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
    return dcg


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at K."""
    _validate_k(k)
    if not retrieved_ids or not relevance_grades:
        return 0.0
    for doc_id, grade in relevance_grades.items():
        if float(grade) < 0.0:
            raise ValueError(f"Relevance grade for {doc_id!r} must be non-negative.")

    ideal_grades = sorted((float(g) for g in relevance_grades.values() if g > 0.0), reverse=True)[
        :k
    ]
    if not ideal_grades:
        return 0.0

    idcg = sum(
        (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(ideal_grades, start=1)
    )
    if idcg <= 0.0:
        return 0.0

    actual_dcg = dcg_at_k(retrieved_ids, relevance_grades, k)
    return actual_dcg / idcg


@dataclass(frozen=True)
class QueryJudgment:
    """Relevance judgment for a single evaluation query."""

    query_id: str
    query: str
    relevant_ids: frozenset[str]
    relevance_grades: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.relevance_grades and self.relevant_ids:
            object.__setattr__(
                self,
                "relevance_grades",
                {doc_id: 1.0 for doc_id in self.relevant_ids},
            )


@dataclass(frozen=True)
class QueryEvaluationResult:
    """Per-query evaluation metrics."""

    query_id: str
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    dcg_at_k: float
    ndcg_at_k: float
    hit_rate_at_k: float
    average_precision: float


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate and per-query retrieval evaluation report."""

    k: int
    num_queries: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_dcg_at_k: float
    mean_ndcg_at_k: float
    hit_rate_at_k: float
    map_score: float
    per_query: list[QueryEvaluationResult]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "k": self.k,
            "num_queries": self.num_queries,
            "mean_precision_at_k": self.mean_precision_at_k,
            "mean_recall_at_k": self.mean_recall_at_k,
            "mrr": self.mrr,
            "mean_dcg_at_k": self.mean_dcg_at_k,
            "mean_ndcg_at_k": self.mean_ndcg_at_k,
            "hit_rate_at_k": self.hit_rate_at_k,
            "map": self.map_score,
            "per_query": [
                {
                    "query_id": q.query_id,
                    "precision_at_k": q.precision_at_k,
                    "recall_at_k": q.recall_at_k,
                    "reciprocal_rank": q.reciprocal_rank,
                    "dcg_at_k": q.dcg_at_k,
                    "ndcg_at_k": q.ndcg_at_k,
                    "hit_rate_at_k": q.hit_rate_at_k,
                    "average_precision": q.average_precision,
                }
                for q in self.per_query
            ],
        }


class RetrievalEvaluator:
    """Evaluates retrieved document IDs against query-level relevance judgments."""

    def evaluate(
        self,
        judgments: Sequence[QueryJudgment],
        retrieved_by_query_id: Mapping[str, Sequence[str]],
        *,
        k: int = 5,
    ) -> EvaluationReport:
        _validate_k(k)
        if not judgments:
            raise ValueError("judgments must not be empty.")

        per_query: list[QueryEvaluationResult] = []
        for j in judgments:
            ret_ids = list(retrieved_by_query_id.get(j.query_id, ()))
            per_query.append(
                QueryEvaluationResult(
                    query_id=j.query_id,
                    precision_at_k=precision_at_k(ret_ids, j.relevant_ids, k),
                    recall_at_k=recall_at_k(ret_ids, j.relevant_ids, k),
                    reciprocal_rank=reciprocal_rank(ret_ids, j.relevant_ids),
                    dcg_at_k=dcg_at_k(ret_ids, j.relevance_grades, k),
                    ndcg_at_k=ndcg_at_k(ret_ids, j.relevance_grades, k),
                    hit_rate_at_k=hit_rate_at_k(ret_ids, j.relevant_ids, k),
                    average_precision=average_precision(ret_ids, j.relevant_ids),
                )
            )

        n = len(per_query)
        return EvaluationReport(
            k=k,
            num_queries=n,
            mean_precision_at_k=sum(q.precision_at_k for q in per_query) / n,
            mean_recall_at_k=sum(q.recall_at_k for q in per_query) / n,
            mrr=sum(q.reciprocal_rank for q in per_query) / n,
            mean_dcg_at_k=sum(q.dcg_at_k for q in per_query) / n,
            mean_ndcg_at_k=sum(q.ndcg_at_k for q in per_query) / n,
            hit_rate_at_k=sum(q.hit_rate_at_k for q in per_query) / n,
            map_score=sum(q.average_precision for q in per_query) / n,
            per_query=per_query,
        )
