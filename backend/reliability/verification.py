"""Bounded 8-step answer verification and revision loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.generation.base import LLMGenerator
from backend.reliability.abstention import AbstentionPolicy
from backend.reliability.contradiction import Contradiction, ContradictionDetector
from backend.reliability.hallucination import (
    FaithfulnessReport,
    FaithfulnessVerifier,
    HeuristicFaithfulnessVerifier,
)
from backend.reliability.uncertainty import UncertaintyAssessment, UncertaintyEstimator
from backend.vector_store.base import VectorSearchResult


@dataclass(frozen=True)
class VerificationResult:
    """Complete output of the bounded answer verification workflow."""

    final_answer: str
    verified: bool
    abstained: bool
    revision_count: int
    faithfulness: FaithfulnessReport
    contradictions: list[Contradiction]
    uncertainty: UncertaintyAssessment
    abstention_reasons: list[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""


class VerificationLoop:
    """Implements bounded draft -> claim extraction -> citation/faithfulness check -> revision -> abstention."""

    def __init__(
        self,
        *,
        generator: LLMGenerator,
        verifier: FaithfulnessVerifier | None = None,
        contradiction_detector: ContradictionDetector | None = None,
        uncertainty_estimator: UncertaintyEstimator | None = None,
        abstention_policy: AbstentionPolicy | None = None,
        max_revisions: int = 2,
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be non-negative.")
        self.generator = generator
        self.verifier = verifier if verifier is not None else HeuristicFaithfulnessVerifier()
        self.contradiction_detector = (
            contradiction_detector
            if contradiction_detector is not None
            else ContradictionDetector()
        )
        self.uncertainty_estimator = (
            uncertainty_estimator if uncertainty_estimator is not None else UncertaintyEstimator()
        )
        self.abstention_policy = (
            abstention_policy if abstention_policy is not None else AbstentionPolicy()
        )
        self.max_revisions = max_revisions

    def run(
        self,
        query: str,
        context: str,
        retrieved_results: Sequence[VectorSearchResult],
    ) -> VerificationResult:
        """Execute bounded verification loop and return final verified or abstained answer."""
        contradictions = self.contradiction_detector.detect(retrieved_results)
        conflicting_ids = {c.chunk_id_a for c in contradictions} | {
            c.chunk_id_b for c in contradictions
        }

        # Step 1: Generate initial draft (unless no evidence and abstention enabled)
        if not retrieved_results and self.abstention_policy.enabled:
            empty_faith = self.verifier.verify("", [], conflicting_chunk_ids=conflicting_ids)
            unc = self.uncertainty_estimator.assess(
                faithfulness=empty_faith,
                contradictions=contradictions,
                retrieved_count=0,
            )
            abstain = self.abstention_policy.evaluate(
                retrieved_count=0,
                faithfulness=empty_faith,
                uncertainty=unc,
            )
            return VerificationResult(
                final_answer=abstain.message,
                verified=False,
                abstained=True,
                revision_count=0,
                faithfulness=empty_faith,
                contradictions=contradictions,
                uncertainty=unc,
                abstention_reasons=abstain.reasons,
                provider=self.generator.provider_name,
                model=self.generator.model_name,
            )

        gen_res = self.generator.generate(query, context, retrieved_results=retrieved_results)
        current_answer = gen_res.answer
        faith_report = self.verifier.verify(
            current_answer,
            retrieved_results,
            conflicting_chunk_ids=conflicting_ids,
        )

        # Steps 6-7: Bounded revision when unsupported claims or invalid citations exist
        revisions_used = 0
        for _ in range(self.max_revisions):
            if faith_report.is_faithful:
                break
            revisions_used += 1
            revision_prompt = (
                f"{query}\n\n"
                "Revise your previous answer so EVERY claim is directly supported by the "
                "provided context with valid [Source N] citations. Remove unsupported claims: "
                f"{faith_report.unsupported_claims}"
            )
            rev_res = self.generator.generate(
                revision_prompt,
                context,
                retrieved_results=retrieved_results,
            )
            current_answer = rev_res.answer
            faith_report = self.verifier.verify(
                current_answer,
                retrieved_results,
                conflicting_chunk_ids=conflicting_ids,
            )

        # Step 8: Uncertainty & Abstention check
        uncertainty = self.uncertainty_estimator.assess(
            faithfulness=faith_report,
            contradictions=contradictions,
            retrieved_count=len(retrieved_results),
        )
        abstention = self.abstention_policy.evaluate(
            retrieved_count=len(retrieved_results),
            faithfulness=faith_report,
            uncertainty=uncertainty,
        )

        if abstention.should_abstain:
            return VerificationResult(
                final_answer=abstention.message,
                verified=False,
                abstained=True,
                revision_count=revisions_used,
                faithfulness=faith_report,
                contradictions=contradictions,
                uncertainty=uncertainty,
                abstention_reasons=abstention.reasons,
                provider=gen_res.provider,
                model=gen_res.model,
            )

        final_text = current_answer
        if contradictions and "[Conflict Notice:" not in final_text:
            final_text = (
                f"{final_text}\n"
                "[Conflict Notice: Unresolved conflicting evidence detected across retrieved sources.]"
            )

        return VerificationResult(
            final_answer=final_text,
            verified=faith_report.is_faithful,
            abstained=False,
            revision_count=revisions_used,
            faithfulness=faith_report,
            contradictions=contradictions,
            uncertainty=uncertainty,
            abstention_reasons=[],
            provider=gen_res.provider,
            model=gen_res.model,
        )
