"""Self-reflective retrieval quality evaluator and bounded corrective RAG controller.

NOTE: Heuristic relevance and coverage scores produced here are explicit lexical
and rank-based heuristics, NOT calibrated probabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from backend.intelligence.models import QueryAnalysis
from backend.orchestration.models import (
    AnswerabilityStatus,
    CorrectiveAction,
    CorrectiveAssessment,
)
from backend.retrieval.bm25 import SimpleTokenizer
from backend.vector_store.base import VectorSearchResult


class RetrievalQualityEvaluator:
    """Evaluates evidence relevance, keyword coverage, and sufficiency using explicit heuristics."""

    def __init__(
        self,
        *,
        min_coverage_threshold: float = 0.4,
        min_results: int = 1,
    ) -> None:
        if not 0.0 <= min_coverage_threshold <= 1.0:
            raise ValueError("min_coverage_threshold must be in [0.0, 1.0].")
        if min_results <= 0:
            raise ValueError("min_results must be a positive integer.")
        self.min_coverage_threshold = min_coverage_threshold
        self.min_results = min_results
        self._tokenizer = SimpleTokenizer()

    def evaluate(
        self,
        query: str,
        analysis: QueryAnalysis,
        results: Sequence[VectorSearchResult],
        *,
        contradictions: Sequence[str] = (),
    ) -> CorrectiveAssessment:
        """Assess whether `results` provide sufficient evidence to answer `query`."""
        if not results or len(results) < self.min_results:
            return CorrectiveAssessment(
                relevance_heuristic=0.0,
                coverage_heuristic=0.0,
                is_sufficient=False,
                answerability=AnswerabilityStatus.INSUFFICIENT_EVIDENCE,
                missing_keywords=list(analysis.keywords),
                contradiction_indicators=list(contradictions),
                notes="No sufficient retrieved chunks met minimum result threshold.",
            )

        q_keywords = (
            set(analysis.keywords) if analysis.keywords else set(self._tokenizer.tokenize(query))
        )
        evidence_tokens: set[str] = set()
        for r in results:
            evidence_tokens.update(self._tokenizer.tokenize(r.chunk.text))

        if q_keywords:
            matched = q_keywords & evidence_tokens
            missing = sorted(q_keywords - evidence_tokens)
            coverage = len(matched) / len(q_keywords)
        else:
            missing = []
            coverage = 1.0 if results else 0.0

        # Heuristic relevance combines top-result token overlap and coverage
        top_tokens = set(self._tokenizer.tokenize(results[0].chunk.text))
        top_overlap = len(q_keywords & top_tokens) / len(q_keywords) if q_keywords else 0.5
        relevance_heuristic = 0.5 * coverage + 0.5 * top_overlap

        is_sufficient = coverage >= self.min_coverage_threshold and len(results) >= self.min_results
        if is_sufficient and not contradictions:
            answerability = AnswerabilityStatus.ANSWERABLE
        elif is_sufficient or coverage > 0.0:
            answerability = (
                AnswerabilityStatus.PARTIALLY_ANSWERABLE
                if coverage > 0.0
                else AnswerabilityStatus.INSUFFICIENT_EVIDENCE
            )
        else:
            answerability = AnswerabilityStatus.INSUFFICIENT_EVIDENCE

        return CorrectiveAssessment(
            relevance_heuristic=relevance_heuristic,
            coverage_heuristic=coverage,
            is_sufficient=is_sufficient,
            answerability=answerability,
            missing_keywords=missing,
            contradiction_indicators=list(contradictions),
            notes=(
                "Sufficient lexical/keyword evidence coverage."
                if is_sufficient
                else f"Low heuristic keyword coverage ({coverage:.2f} < {self.min_coverage_threshold:.2f})."
            ),
        )


class CorrectiveRAGController:
    """Executes bounded corrective retrieval retries and abstains when evidence is insufficient."""

    def __init__(
        self,
        *,
        evaluator: RetrievalQualityEvaluator | None = None,
        max_retries: int = 2,
        abstain_on_insufficient: bool = True,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        self.evaluator = evaluator if evaluator is not None else RetrievalQualityEvaluator()
        self.max_retries = max_retries
        self.abstain_on_insufficient = abstain_on_insufficient

    def run_with_correction(
        self,
        *,
        query: str,
        analysis: QueryAnalysis,
        initial_results: Sequence[VectorSearchResult],
        fallback_strategy: str,
        retrieve_fn: Callable[[str, str], list[VectorSearchResult]],
        contradictions: Sequence[str] = (),
    ) -> tuple[list[VectorSearchResult], CorrectiveAssessment, list[CorrectiveAction]]:
        """Evaluate initial results and run bounded corrective retries if insufficient."""
        best_results = list(initial_results)
        best_assessment = self.evaluator.evaluate(
            query, analysis, best_results, contradictions=contradictions
        )
        actions: list[CorrectiveAction] = []

        if best_assessment.is_sufficient or self.max_retries == 0:
            return best_results, best_assessment, actions

        retry_plans: list[tuple[str, str]] = []
        if best_assessment.missing_keywords:
            focused = " ".join(best_assessment.missing_keywords + analysis.entities)
            if focused.strip():
                retry_plans.append((focused.strip(), "sparse"))
        retry_plans.append((analysis.normalized_query, fallback_strategy))

        for attempt_idx, (retry_q, retry_strat) in enumerate(
            retry_plans[: self.max_retries], start=1
        ):
            cand_results = retrieve_fn(retry_q, retry_strat)
            cand_assessment = self.evaluator.evaluate(
                query, analysis, cand_results, contradictions=contradictions
            )
            actions.append(
                CorrectiveAction(
                    attempt=attempt_idx,
                    query_used=retry_q,
                    strategy_used=retry_strat,
                    results_count=len(cand_results),
                    sufficiency_after=cand_assessment.is_sufficient,
                )
            )
            if cand_assessment.coverage_heuristic > best_assessment.coverage_heuristic or (
                cand_assessment.is_sufficient and not best_assessment.is_sufficient
            ):
                best_results = cand_results
                best_assessment = cand_assessment
            if best_assessment.is_sufficient:
                break

        return best_results, best_assessment, actions
