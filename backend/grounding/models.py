"""Typed models for claim extraction, citation validation, and evidence attribution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class ClaimSupportStatus(StrEnum):
    """Support classification for an individual factual claim."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class FactualClaim:
    """Single factual statement extracted from a generated answer."""

    claim_id: str
    text: str
    sentence_index: int


@dataclass(frozen=True)
class CitationReference:
    """Parsed or attributed citation pointing to a retrieved source chunk."""

    raw_tag: str
    source_rank: int | None = None
    chunk_id: str | None = None
    doc_id: str | None = None
    filename: str | None = None
    page_number: int | None = None
    is_valid: bool = True
    error: str | None = None


@dataclass(frozen=True)
class ClaimAttribution:
    """Links a FactualClaim to supporting/conflicting CitationReferences."""

    claim: FactualClaim
    status: ClaimSupportStatus
    citations: list[CitationReference] = field(default_factory=list)
    overlap_heuristic: float = 0.0
    notes: str = ""


@dataclass(frozen=True)
class CitationValidationReport:
    """Validation summary of all citations in an answer."""

    total_citations: int
    valid_citations: int
    invalid_citations: list[CitationReference] = field(default_factory=list)
    unknown_source_ids: list[str] = field(default_factory=list)
    malformed_tags: list[str] = field(default_factory=list)
    citation_validity_rate: float = 1.0


@dataclass(frozen=True)
class GroundedAnswer:
    """Complete grounded answer with claim-level attribution and validation."""

    raw_answer: str
    formatted_answer: str
    claims: list[ClaimAttribution]
    validation_report: CitationValidationReport
    evidence_coverage: float
    supported_count: int
    partially_supported_count: int
    unsupported_count: int
    conflicting_count: int
