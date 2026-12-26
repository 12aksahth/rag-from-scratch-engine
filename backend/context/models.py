"""Typed models for Context Engineering decisions and packages."""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.vector_store.base import VectorSearchResult


@dataclass(frozen=True)
class ContextItemDecision:
    """Audit record explaining why a candidate was selected or rejected."""

    chunk_id: str
    selected: bool
    reason: str
    estimated_tokens: int
    relevance_score: float
    mmr_score: float | None = None


@dataclass(frozen=True)
class ContextPackage:
    """Final packed context with full provenance and selection/rejection audit trail."""

    formatted_context: str
    selected_results: list[VectorSearchResult]
    decisions: list[ContextItemDecision] = field(default_factory=list)
    total_tokens_used: int = 0
    token_budget: int = 0
    evidence_coverage: float = 0.0
    stripped_injection_lines: int = 0
