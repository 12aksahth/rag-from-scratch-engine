"""Retrieval evaluation metrics and reporting framework."""

from backend.evaluation.metrics import (
    EvaluationReport,
    QueryEvaluationResult,
    QueryJudgment,
    RetrievalEvaluator,
    average_precision,
    dcg_at_k,
    hit_rate_at_k,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "EvaluationReport",
    "QueryEvaluationResult",
    "QueryJudgment",
    "RetrievalEvaluator",
    "average_precision",
    "dcg_at_k",
    "hit_rate_at_k",
    "mean_average_precision",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
