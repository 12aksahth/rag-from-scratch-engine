"""Retrieval and Phase 3 evaluation metrics and reporting framework."""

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
from backend.evaluation.phase3_metrics import (
    answerability_accuracy,
    classification_accuracy,
    context_precision,
    context_recall,
    faithfulness_proxy,
    multi_hop_completion_rate,
)

__all__ = [
    "EvaluationReport",
    "QueryEvaluationResult",
    "QueryJudgment",
    "RetrievalEvaluator",
    "answerability_accuracy",
    "average_precision",
    "classification_accuracy",
    "context_precision",
    "context_recall",
    "dcg_at_k",
    "faithfulness_proxy",
    "hit_rate_at_k",
    "mean_average_precision",
    "mean_reciprocal_rank",
    "multi_hop_completion_rate",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
