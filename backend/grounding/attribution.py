"""Evidence attribution linking extracted claims to retrieved source chunks."""

from __future__ import annotations

from collections.abc import Sequence

from backend.grounding.citations import CitationFormatter
from backend.grounding.claims import ClaimExtractor, DeterministicClaimExtractor
from backend.grounding.models import (
    ClaimAttribution,
    ClaimSupportStatus,
    GroundedAnswer,
)
from backend.grounding.validator import CitationValidator
from backend.retrieval.bm25 import SimpleTokenizer
from backend.vector_store.base import VectorSearchResult


class EvidenceAttributor:
    """Attributes factual claims to retrieved chunks and validates citations."""

    def __init__(
        self,
        *,
        claim_extractor: ClaimExtractor | None = None,
        full_support_threshold: float = 0.55,
        partial_support_threshold: float = 0.25,
    ) -> None:
        if not 0.0 <= partial_support_threshold <= full_support_threshold <= 1.0:
            raise ValueError(
                "Require 0 <= partial_support_threshold <= full_support_threshold <= 1."
            )
        self.claim_extractor = (
            claim_extractor if claim_extractor is not None else DeterministicClaimExtractor()
        )
        self.full_support_threshold = full_support_threshold
        self.partial_support_threshold = partial_support_threshold
        self._validator = CitationValidator()
        self._formatter = CitationFormatter()
        self._tokenizer = SimpleTokenizer()

    def attribute(
        self,
        answer: str,
        retrieved_results: Sequence[VectorSearchResult],
        *,
        conflicting_chunk_ids: set[str] | frozenset[str] = frozenset(),
    ) -> GroundedAnswer:
        """Extract claims, match against evidence, validate citations, and compute coverage."""
        claims = self.claim_extractor.extract(answer)
        validation = self._validator.validate(answer, retrieved_results)
        result_token_sets = [
            (res, set(self._tokenizer.tokenize(res.chunk.text))) for res in retrieved_results
        ]

        attributions: list[ClaimAttribution] = []
        supported_cnt = 0
        partial_cnt = 0
        unsupported_cnt = 0
        conflicting_cnt = 0

        for claim in claims:
            c_tokens = set(self._tokenizer.tokenize(claim.text))
            best_overlap = 0.0
            supporting_refs = []

            for res, r_tokens in result_token_sets:
                overlap = len(c_tokens & r_tokens) / len(c_tokens) if c_tokens else 0.0
                if overlap >= self.partial_support_threshold:
                    supporting_refs.append(self._formatter.build_reference_from_result(res))
                if overlap > best_overlap:
                    best_overlap = overlap

            matched_cids = {ref.chunk_id for ref in supporting_refs if ref.chunk_id}
            if matched_cids & set(conflicting_chunk_ids):
                status = ClaimSupportStatus.CONFLICTING
                conflicting_cnt += 1
            elif best_overlap >= self.full_support_threshold:
                status = ClaimSupportStatus.SUPPORTED
                supported_cnt += 1
            elif best_overlap >= self.partial_support_threshold:
                status = ClaimSupportStatus.PARTIALLY_SUPPORTED
                partial_cnt += 1
            else:
                status = ClaimSupportStatus.UNSUPPORTED
                unsupported_cnt += 1

            attributions.append(
                ClaimAttribution(
                    claim=claim,
                    status=status,
                    citations=supporting_refs,
                    overlap_heuristic=best_overlap,
                )
            )

        total_claims = len(attributions)
        coverage = (supported_cnt + 0.5 * partial_cnt) / total_claims if total_claims > 0 else 0.0
        formatted = self._formatter.format_grounded_summary(attributions)

        return GroundedAnswer(
            raw_answer=answer,
            formatted_answer=formatted or answer,
            claims=attributions,
            validation_report=validation,
            evidence_coverage=coverage,
            supported_count=supported_cnt,
            partially_supported_count=partial_cnt,
            unsupported_count=unsupported_cnt,
            conflicting_count=conflicting_cnt,
        )
