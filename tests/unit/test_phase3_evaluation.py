"""Unit tests for Phase 3 evaluation metrics and benchmark smoke execution."""

from __future__ import annotations

import pytest

from backend.evaluation import (
    answerability_accuracy,
    classification_accuracy,
    context_precision,
    context_recall,
    faithfulness_proxy,
    multi_hop_completion_rate,
)
from backend.orchestration.models import AnswerabilityStatus, MultiHopResult
from benchmarks.phase3_benchmarks import run_phase3_benchmarks


def test_phase3_evaluation_metrics() -> None:
    assert classification_accuracy(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(2.0 / 3.0)
    assert context_precision(["BM25 term frequency", "unrelated text"], {"bm25"}) == 0.5
    assert context_recall(["BM25 term frequency"], {"bm25", "rrf"}) == 0.5
    assert faithfulness_proxy("BM25 uses term frequency", "BM25 uses term frequency and IDF") == 1.0
    assert faithfulness_proxy("", "context") == 0.0

    mh_ok = MultiHopResult(
        hops=[], merged_results=[], completed_all_hops=True, stopped_reason="completed"
    )
    mh_no = MultiHopResult(
        hops=[], merged_results=[], completed_all_hops=False, stopped_reason="max_hops_reached"
    )
    assert multi_hop_completion_rate([mh_ok, mh_no]) == 0.5

    assert (
        answerability_accuracy(
            [AnswerabilityStatus.ANSWERABLE, AnswerabilityStatus.ABSTAINED],
            [AnswerabilityStatus.ANSWERABLE, AnswerabilityStatus.ABSTAINED],
        )
        == 1.0
    )


def test_phase3_benchmark_smoke() -> None:
    report = run_phase3_benchmarks(top_k=3, num_distractors=30)
    assert len(report.strategies) == 8
    assert report.intent_accuracy == 1.0
    assert report.routing_accuracy == 1.0

    by_name = {s.strategy: s for s in report.strategies}
    assert by_name["phase3_corrective_pipeline"].recall_at_k > 0.5
    assert by_name["phase3_graph"].recall_at_k > 0.3
