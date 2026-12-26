"""Phase 4 Grounded Answer & Citation Engine."""

from backend.grounding.attribution import EvidenceAttributor
from backend.grounding.citations import CitationFormatter, CitationParser
from backend.grounding.claims import ClaimExtractor, DeterministicClaimExtractor
from backend.grounding.models import (
    CitationReference,
    CitationValidationReport,
    ClaimAttribution,
    ClaimSupportStatus,
    FactualClaim,
    GroundedAnswer,
)
from backend.grounding.validator import CitationValidator

__all__ = [
    "CitationFormatter",
    "CitationParser",
    "CitationReference",
    "CitationValidationReport",
    "CitationValidator",
    "ClaimAttribution",
    "ClaimExtractor",
    "ClaimSupportStatus",
    "DeterministicClaimExtractor",
    "EvidenceAttributor",
    "FactualClaim",
    "GroundedAnswer",
]
