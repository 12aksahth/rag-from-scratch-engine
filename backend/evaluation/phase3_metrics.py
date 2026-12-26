"""Phase 3 evaluation metrics for query intelligence, context quality, multi-hop, and faithfulness proxies.

NOTE: `faithfulness_proxy` is an explicit lexical-overlap heuristic between
generated answer tokens and retrieved context tokens—it is NOT an NLI or LLM judge.
"""

from __future__ import annotations

from collections.abc import Sequence

from backend.orchestration.models import AnswerabilityStatus, MultiHopResult
from backend.retrieval.bm25 import SimpleTokenizer

_TOKENIZER = SimpleTokenizer()


def classification_accuracy(predicted: Sequence[object], expected: Sequence[object]) -> float:
    """Compute exact-match classification accuracy for intent, routing, or answerability."""
    if len(predicted) != len(expected):
        raise ValueError("predicted and expected must have the same length.")
    if not predicted:
        return 0.0
    matches = sum(1 for p, e in zip(predicted, expected, strict=True) if p == e)
    return matches / len(predicted)


def context_precision(
    selected_texts: Sequence[str], relevant_terms: set[str] | frozenset[str]
) -> float:
    """Fraction of selected context chunks containing at least one relevant term."""
    if not selected_texts:
        return 0.0
    if not relevant_terms:
        return 0.0
    norm_terms = {t.lower() for t in relevant_terms}
    hits = 0
    for text in selected_texts:
        tokens = set(_TOKENIZER.tokenize(text))
        if tokens & norm_terms:
            hits += 1
    return hits / len(selected_texts)


def context_recall(
    selected_texts: Sequence[str], expected_terms: set[str] | frozenset[str]
) -> float:
    """Fraction of expected evidence terms covered across the selected context."""
    if not expected_terms:
        return 1.0
    if not selected_texts:
        return 0.0
    combined_tokens: set[str] = set()
    for text in selected_texts:
        combined_tokens.update(_TOKENIZER.tokenize(text))
    norm_expected = {t.lower() for t in expected_terms}
    return len(combined_tokens & norm_expected) / len(norm_expected)


def multi_hop_completion_rate(results: Sequence[MultiHopResult]) -> float:
    """Fraction of MultiHopResult runs that completed all planned hops without early abort."""
    if not results:
        return 0.0
    completed = sum(1 for r in results if r.completed_all_hops)
    return completed / len(results)


def answerability_accuracy(
    predicted: Sequence[AnswerabilityStatus],
    expected: Sequence[AnswerabilityStatus],
) -> float:
    """Compute exact-match accuracy across AnswerabilityStatus predictions."""
    return classification_accuracy(predicted, expected)


def faithfulness_proxy(answer: str, context: str) -> float:
    """Lexical faithfulness proxy: fraction of answer content tokens grounded in context."""
    if not answer or not answer.strip():
        return 0.0
    if not context or not context.strip():
        return 0.0
    ans_tokens = set(_TOKENIZER.tokenize(answer))
    ctx_tokens = set(_TOKENIZER.tokenize(context))
    if not ans_tokens:
        return 0.0
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)
