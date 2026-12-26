"""Configurable abstention policy when evidence or verification is insufficient."""

from __future__ import annotations

from dataclasses import dataclass

from backend.reliability.hallucination import FaithfulnessReport
from backend.reliability.uncertainty import UncertaintyAssessment

ABSTENTION_MESSAGE = "I cannot answer this reliably from the available evidence."


@dataclass(frozen=True)
class AbstentionDecision:
    """Result of evaluating whether the system must abstain."""

    should_abstain: bool
    message: str
    reasons: list[str]


class AbstentionPolicy:
    """Enforces abstention when evidence is missing, unverified, or too uncertain."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_confidence_heuristic: float = 0.35,
        abstain_on_conflicts: bool = False,
    ) -> None:
        if not 0.0 <= min_confidence_heuristic <= 1.0:
            raise ValueError("min_confidence_heuristic must be in [0.0, 1.0].")
        self.enabled = enabled
        self.min_confidence_heuristic = min_confidence_heuristic
        self.abstain_on_conflicts = abstain_on_conflicts

    def evaluate(
        self,
        *,
        retrieved_count: int,
        faithfulness: FaithfulnessReport,
        uncertainty: UncertaintyAssessment,
    ) -> AbstentionDecision:
        if not self.enabled:
            return AbstentionDecision(should_abstain=False, message="", reasons=[])

        reasons: list[str] = []
        if retrieved_count == 0:
            reasons.append("empty_evidence")
        if uncertainty.confidence_heuristic < self.min_confidence_heuristic:
            reasons.append(
                f"low_confidence_heuristic ({uncertainty.confidence_heuristic:.2f} < "
                f"{self.min_confidence_heuristic:.2f})"
            )
        if not faithfulness.is_faithful and faithfulness.unsupported_claims:
            reasons.append("unverified_unsupported_claims")
        if self.abstain_on_conflicts and uncertainty.has_conflicts:
            reasons.append("conflicting_evidence")
        elif (
            not self.abstain_on_conflicts
            and uncertainty.has_conflicts
            and not faithfulness.unsupported_claims
            and retrieved_count > 0
        ):
            # When abstain_on_conflicts is False and all claims map to retrieved (conflicting) sources,
            # do not abstain solely due to conflict-induced low coverage.
            reasons = [r for r in reasons if not r.startswith("low_confidence_heuristic")]

        should_abstain = len(reasons) > 0
        return AbstentionDecision(
            should_abstain=should_abstain,
            message=ABSTENTION_MESSAGE if should_abstain else "",
            reasons=reasons,
        )
