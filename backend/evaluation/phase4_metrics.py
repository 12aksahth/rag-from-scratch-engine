"""Phase 4 deterministic and extensible RAG evaluation metrics.

NOTE: Deterministic lexical/structural metrics (faithfulness, relevancy,
correctness, completeness, conciseness) are explicit token/citation-based
metrics and are NOT equivalent to semantic LLM/NLI judging.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from backend.grounding.models import GroundedAnswer
from backend.retrieval.bm25 import SimpleTokenizer

_TOK = SimpleTokenizer()


def context_utilization(selected_texts: Sequence[str], answer: str) -> float:
    """Fraction of selected context chunks whose terms are utilized in the answer."""
    if not selected_texts or not answer.strip():
        return 0.0
    ans_tokens = set(_TOK.tokenize(answer))
    if not ans_tokens:
        return 0.0
    used = 0
    for text in selected_texts:
        c_tokens = set(_TOK.tokenize(text))
        if c_tokens and len(c_tokens & ans_tokens) / max(1, len(c_tokens)) >= 0.1:
            used += 1
    return used / len(selected_texts)


def answer_relevancy_score(query: str, answer: str) -> float:
    """Lexical relevancy: fraction of query content tokens addressed by `answer`."""
    q_tokens = set(_TOK.tokenize(query))
    a_tokens = set(_TOK.tokenize(answer))
    if not q_tokens or not a_tokens:
        return 0.0
    return len(q_tokens & a_tokens) / len(q_tokens)


def answer_correctness_score(answer: str, expected_answer: str) -> float:
    """Token F1 between `answer` and `expected_answer` (deterministic lexical metric)."""
    a_tokens = set(_TOK.tokenize(answer))
    e_tokens = set(_TOK.tokenize(expected_answer))
    if not a_tokens or not e_tokens:
        return 0.0
    overlap = len(a_tokens & e_tokens)
    if overlap == 0:
        return 0.0
    prec = overlap / len(a_tokens)
    rec = overlap / len(e_tokens)
    return (2.0 * prec * rec) / (prec + rec)


def completeness_score(answer: str, expected_evidence_terms: Sequence[str]) -> float:
    """Fraction of expected ground-truth terms present in `answer`."""
    if not expected_evidence_terms:
        return 1.0
    a_tokens = set(_TOK.tokenize(answer))
    exp = {t.lower() for t in expected_evidence_terms if t.strip()}
    if not exp:
        return 1.0
    return len(a_tokens & exp) / len(exp)


def conciseness_score(answer: str, *, ideal_max_words: int = 80) -> float:
    """Conciseness in (0, 1]: 1.0 when word count <= ideal_max_words, decaying smoothly."""
    if ideal_max_words <= 0:
        raise ValueError("ideal_max_words must be positive.")
    words = answer.split()
    if not words:
        return 0.0
    if len(words) <= ideal_max_words:
        return 1.0
    return ideal_max_words / len(words)


def citation_precision(grounded: GroundedAnswer) -> float:
    """Fraction of emitted citations that are valid against retrieved sources."""
    return grounded.validation_report.citation_validity_rate


def citation_coverage(grounded: GroundedAnswer) -> float:
    """Fraction of factual claims backed by explicit valid citations.

    Returns 0.0 if factual claims exist but zero explicit citations were emitted,
    preventing uncited answers from appearing grounded.
    """
    if not grounded.claims:
        return 1.0
    if grounded.validation_report.total_citations == 0:
        return 0.0
    covered = sum(1 for attr in grounded.claims if any(c.is_valid for c in attr.citations))
    return covered / len(grounded.claims)


def citation_recall(
    grounded: GroundedAnswer, expected_source_ids: set[str] | frozenset[str]
) -> float:
    """Fraction of expected source chunk/doc IDs cited across the grounded answer."""
    if not expected_source_ids:
        return 1.0
    cited_ids: set[str] = set()
    for attr in grounded.claims:
        for ref in attr.citations:
            if ref.is_valid:
                if ref.chunk_id:
                    cited_ids.add(ref.chunk_id)
                if ref.doc_id:
                    cited_ids.add(ref.doc_id)
    return len(cited_ids & set(expected_source_ids)) / len(expected_source_ids)


def unsupported_claim_rate(grounded: GroundedAnswer) -> float:
    """Fraction of extracted claims that are unsupported."""
    total = len(grounded.claims)
    if total == 0:
        return 0.0
    return grounded.unsupported_count / total


def abstention_accuracy(
    predicted_abstained: Sequence[bool], expected_abstained: Sequence[bool]
) -> float:
    """Exact-match accuracy on abstention decisions."""
    if len(predicted_abstained) != len(expected_abstained):
        raise ValueError("predicted_abstained and expected_abstained must have the same length.")
    if not predicted_abstained:
        return 0.0
    hits = sum(1 for p, e in zip(predicted_abstained, expected_abstained, strict=True) if p == e)
    return hits / len(predicted_abstained)


def hallucination_detection_metrics(
    predicted_flagged: Sequence[bool],
    actual_hallucinated: Sequence[bool],
) -> tuple[float, float]:
    """Return (precision, recall) for hallucination detection."""
    if len(predicted_flagged) != len(actual_hallucinated):
        raise ValueError("Sequences must have the same length.")
    tp = sum(1 for p, a in zip(predicted_flagged, actual_hallucinated, strict=True) if p and a)
    fp = sum(1 for p, a in zip(predicted_flagged, actual_hallucinated, strict=True) if p and not a)
    fn = sum(1 for p, a in zip(predicted_flagged, actual_hallucinated, strict=True) if not p and a)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return prec, rec


def contradiction_detection_rate(
    detected_flags: Sequence[bool],
    expected_conflicts: Sequence[bool],
) -> float:
    """Recall on queries containing known contradictory evidence."""
    if len(detected_flags) != len(expected_conflicts):
        raise ValueError("Sequences must have the same length.")
    total_conflicts = sum(1 for e in expected_conflicts if e)
    if total_conflicts == 0:
        return 1.0
    hits = sum(1 for d, e in zip(detected_flags, expected_conflicts, strict=True) if d and e)
    return hits / total_conflicts


@dataclass(frozen=True)
class JudgeVerdict:
    """Optional model-judged evaluation verdict."""

    judge_model: str
    score: float
    rationale: str


class LLMJudge(ABC):
    """Optional interface for model-based evaluation (disabled by default)."""

    @property
    @abstractmethod
    def judge_model_name(self) -> str:
        """Identifier of the judge model."""

    @abstractmethod
    def judge(self, query: str, context: str, answer: str) -> JudgeVerdict:
        """Score an answer using an external or local judge model."""
