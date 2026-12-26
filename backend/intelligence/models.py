"""Typed data models for the Phase 3 Query Intelligence Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class QueryIntent(StrEnum):
    """Supported query intent categories."""

    FACTUAL = "factual"
    SEMANTIC = "semantic"
    COMPARISON = "comparison"
    PROCEDURAL = "procedural"
    MULTI_HOP = "multi_hop"
    EXPLORATORY = "exploratory"


class QueryComplexity(StrEnum):
    """Estimated query complexity tiers."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


@dataclass(frozen=True)
class QueryAnalysis:
    """Explainable output from QueryAnalyzer."""

    original_query: str
    normalized_query: str
    intent: QueryIntent
    complexity: QueryComplexity
    keywords: list[str]
    entities: list[str]
    token_count: int
    information_density: float
    is_ambiguous: bool
    ambiguity_reasons: list[str] = field(default_factory=list)
    rationale: str = ""
    confidence_heuristic: float = 0.0


@dataclass(frozen=True)
class QueryRewriteResult:
    """Traceable query rewrite output preserving original user intent."""

    original_query: str
    normalized_query: str
    rewrites: list[str]
    applied_rules: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SubQuestion:
    """A decomposed subquestion with explicit dependency IDs."""

    sub_id: str
    text: str
    depends_on: tuple[str, ...] = ()
    order: int = 0


@dataclass(frozen=True)
class DecompositionResult:
    """Structured decomposition of a compound or multi-hop query."""

    original_query: str
    is_decomposed: bool
    subquestions: list[SubQuestion]
    cycle_detected: bool = False
    reason: str = ""


@dataclass(frozen=True)
class HyDEResult:
    """Hypothetical document output, strictly flagged as non-evidential."""

    original_query: str
    hypothetical_text: str
    generator_name: str
    is_hypothetical: bool = True
    is_citable_evidence: bool = False


@dataclass(frozen=True)
class RoutingDecision:
    """Explainable retrieval strategy selection with fallback."""

    selected_strategy: str
    fallback_strategy: str
    confidence_heuristic: float
    reasons: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
