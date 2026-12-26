"""Typed models for Multi-Hop, Corrective RAG, and AdvancedRAGPipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from backend.app.pipeline import SourceReference
from backend.context.models import ContextPackage
from backend.generation.base import GenerationResult
from backend.intelligence.models import (
    DecompositionResult,
    QueryAnalysis,
    QueryRewriteResult,
    RoutingDecision,
)
from backend.vector_store.base import VectorSearchResult


class AnswerabilityStatus(StrEnum):
    """Answerability assessment based on retrieved evidence."""

    ANSWERABLE = "answerable"
    PARTIALLY_ANSWERABLE = "partially_answerable"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ABSTAINED = "abstained"


@dataclass(frozen=True)
class ExecutionTraceStep:
    """Single stage record in the AdvancedRAGPipeline execution trace."""

    stage: str
    status: str
    duration_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HopEvidence:
    """Evidence collected during a single hop of multi-hop retrieval."""

    hop_index: int
    sub_id: str
    query: str
    results: list[VectorSearchResult]


@dataclass(frozen=True)
class MultiHopResult:
    """Aggregated, deduplicated result of bounded multi-hop retrieval."""

    hops: list[HopEvidence]
    merged_results: list[VectorSearchResult]
    completed_all_hops: bool
    stopped_reason: str
    contradictions_detected: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CorrectiveAssessment:
    """Heuristic retrieval quality and sufficiency evaluation."""

    relevance_heuristic: float
    coverage_heuristic: float
    is_sufficient: bool
    answerability: AnswerabilityStatus
    missing_keywords: list[str] = field(default_factory=list)
    contradiction_indicators: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass(frozen=True)
class CorrectiveAction:
    """Record of a bounded corrective retrieval attempt."""

    attempt: int
    query_used: str
    strategy_used: str
    results_count: int
    sufficiency_after: bool


@dataclass(frozen=True)
class AdvancedRAGResponse:
    """Complete, traceable output from AdvancedRAGPipeline."""

    query: str
    answer: str
    answerability: AnswerabilityStatus
    abstained: bool
    sources: list[SourceReference]
    context_package: ContextPackage
    query_analysis: QueryAnalysis
    rewrite_result: QueryRewriteResult
    decomposition: DecompositionResult
    routing_decision: RoutingDecision
    corrective_assessment: CorrectiveAssessment
    corrective_actions: list[CorrectiveAction] = field(default_factory=list)
    trace: list[ExecutionTraceStep] = field(default_factory=list)
    generation: GenerationResult | None = None
    total_duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
