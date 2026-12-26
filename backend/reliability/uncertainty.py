"""Uncertainty estimation tracking missing evidence and conflicting sources."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.reliability.contradiction import Contradiction
from backend.reliability.hallucination import FaithfulnessReport


@dataclass(frozen=True)
class UncertaintyAssessment:
    """Transparent uncertainty indicator (explicitly heuristic, not calibrated)."""

    uncertainty_heuristic: float
    confidence_heuristic: float
    has_missing_evidence: bool
    has_conflicts: bool
    reasons: list[str] = field(default_factory=list)
    methodology: str = "heuristic_evidence_and_conflict_aggregation"


class UncertaintyEstimator:
    """Estimates uncertainty from faithfulness, missing evidence, and contradictions."""

    def assess(
        self,
        *,
        faithfulness: FaithfulnessReport,
        contradictions: Sequence[Contradiction],
        retrieved_count: int,
    ) -> UncertaintyAssessment:
        reasons: list[str] = []
        has_missing = retrieved_count == 0 or len(faithfulness.unsupported_claims) > 0
        has_conflicts = len(contradictions) > 0

        if retrieved_count == 0:
            reasons.append("no_retrieved_evidence")
        if faithfulness.unsupported_claims:
            reasons.append(f"{len(faithfulness.unsupported_claims)}_unsupported_claims")
        if has_conflicts:
            reasons.append(f"{len(contradictions)}_contradictions_detected")

        base_conf = faithfulness.faithfulness_heuristic
        # If claims are grounded in retrieved sources but sources conflict, keep partial groundness
        if (
            has_conflicts
            and faithfulness.grounded_answer is not None
            and faithfulness.grounded_answer.conflicting_count > 0
            and base_conf == 0.0
        ):
            base_conf = 0.5
        if has_conflicts:
            base_conf = max(0.0, base_conf - 0.1)
        if retrieved_count == 0:
            base_conf = 0.0

        return UncertaintyAssessment(
            uncertainty_heuristic=1.0 - base_conf,
            confidence_heuristic=base_conf,
            has_missing_evidence=has_missing,
            has_conflicts=has_conflicts,
            reasons=reasons,
        )
