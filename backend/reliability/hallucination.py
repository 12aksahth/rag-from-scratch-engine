"""Faithfulness verification and hallucination detection (lexical/structural + extensible ABC)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.grounding.attribution import EvidenceAttributor
from backend.grounding.models import ClaimSupportStatus, GroundedAnswer
from backend.vector_store.base import VectorSearchResult


@dataclass(frozen=True)
class FaithfulnessReport:
    """Verification report distinguishing heuristic scores from semantic NLI."""

    faithfulness_heuristic: float
    is_faithful: bool
    unsupported_claims: list[str] = field(default_factory=list)
    method: str = "heuristic_lexical_structural"
    is_semantic_judge: bool = False
    grounded_answer: GroundedAnswer | None = None


class FaithfulnessVerifier(ABC):
    """Abstract interface for claim-level faithfulness verification."""

    @abstractmethod
    def verify(
        self,
        answer: str,
        retrieved_results: Sequence[VectorSearchResult],
        *,
        conflicting_chunk_ids: set[str] | frozenset[str] = frozenset(),
    ) -> FaithfulnessReport:
        """Verify whether `answer` is faithful to `retrieved_results`."""


class HeuristicFaithfulnessVerifier(FaithfulnessVerifier):
    """Deterministic lexical/structural faithfulness verifier (NOT a semantic NLI model)."""

    def __init__(
        self,
        *,
        attributor: EvidenceAttributor | None = None,
        min_faithfulness_threshold: float = 0.5,
        max_unsupported_claims: int = 0,
    ) -> None:
        if not 0.0 <= min_faithfulness_threshold <= 1.0:
            raise ValueError("min_faithfulness_threshold must be in [0.0, 1.0].")
        if max_unsupported_claims < 0:
            raise ValueError("max_unsupported_claims must be non-negative.")
        self.attributor = attributor if attributor is not None else EvidenceAttributor()
        self.min_faithfulness_threshold = min_faithfulness_threshold
        self.max_unsupported_claims = max_unsupported_claims

    def verify(
        self,
        answer: str,
        retrieved_results: Sequence[VectorSearchResult],
        *,
        conflicting_chunk_ids: set[str] | frozenset[str] = frozenset(),
    ) -> FaithfulnessReport:
        grounded = self.attributor.attribute(
            answer,
            retrieved_results,
            conflicting_chunk_ids=conflicting_chunk_ids,
        )
        unsupported = [
            c.claim.text for c in grounded.claims if c.status == ClaimSupportStatus.UNSUPPORTED
        ]
        score = grounded.evidence_coverage
        is_faithful = (
            score >= self.min_faithfulness_threshold
            and len(unsupported) <= self.max_unsupported_claims
            and grounded.validation_report.citation_validity_rate >= 1.0
        )
        return FaithfulnessReport(
            faithfulness_heuristic=score,
            is_faithful=is_faithful,
            unsupported_claims=unsupported,
            method="heuristic_lexical_structural",
            is_semantic_judge=False,
            grounded_answer=grounded,
        )
