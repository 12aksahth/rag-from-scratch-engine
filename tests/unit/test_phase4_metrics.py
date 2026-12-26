"""Unit tests for Phase 4 evaluation metrics, runner, and benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.evaluation import (
    Phase4EvaluationRunner,
    SystemEvalOutput,
    abstention_accuracy,
    answer_correctness_score,
    answer_relevancy_score,
    build_phase4_eval_dataset,
    citation_coverage,
    citation_precision,
    citation_recall,
    completeness_score,
    conciseness_score,
    context_utilization,
    contradiction_detection_rate,
    hallucination_detection_metrics,
    unsupported_claim_rate,
)
from benchmarks.phase4_benchmarks import run_phase4_benchmarks


def test_phase4_metrics_and_edge_cases() -> None:
    assert context_utilization(["BM25 term frequency"], "BM25 uses term frequency.") == 1.0
    assert context_utilization([], "answer") == 0.0
    assert answer_relevancy_score("BM25 term frequency", "BM25 uses term frequency.") == 1.0
    assert answer_correctness_score("BM25 uses TF", "BM25 uses TF") == 1.0
    assert answer_correctness_score("", "expected") == 0.0
    assert completeness_score("BM25 uses IDF", ["bm25", "idf", "missing"]) == pytest.approx(
        2.0 / 3.0
    )
    assert conciseness_score("short answer", ideal_max_words=10) == 1.0
    assert conciseness_score(" ".join(["w"] * 20), ideal_max_words=10) == 0.5
    assert abstention_accuracy([True, False], [True, False]) == 1.0

    prec, rec = hallucination_detection_metrics([True, False, True], [True, False, False])
    assert prec == 0.5 and rec == 1.0
    assert contradiction_detection_rate([True, False], [True, True]) == 0.5

    # Hand-calculated citation & edge-case metric checks
    from backend.grounding.models import (
        CitationReference,
        CitationValidationReport,
        ClaimAttribution,
        ClaimSupportStatus,
        FactualClaim,
        GroundedAnswer,
    )

    c_valid = CitationReference(
        raw_tag="[Source 1]", source_rank=1, chunk_id="ch1", doc_id="d1", is_valid=True
    )
    c_bad = CitationReference(
        raw_tag="[Source 99]", source_rank=99, is_valid=False, error="unknown"
    )
    ga = GroundedAnswer(
        raw_answer="Claim 1 [Source 1]. Claim 2 [Source 99].",
        formatted_answer="Claim 1 [Source 1]. Claim 2 [Source 99].",
        claims=[
            ClaimAttribution(
                claim=FactualClaim(claim_id="c1", text="Claim 1.", sentence_index=0),
                status=ClaimSupportStatus.SUPPORTED,
                citations=[c_valid],
            ),
            ClaimAttribution(
                claim=FactualClaim(claim_id="c2", text="Claim 2.", sentence_index=1),
                status=ClaimSupportStatus.UNSUPPORTED,
                citations=[c_bad],
            ),
        ],
        validation_report=CitationValidationReport(
            total_citations=2,
            valid_citations=1,
            invalid_citations=[c_bad],
            citation_validity_rate=0.5,
        ),
        evidence_coverage=0.5,
        supported_count=1,
        partially_supported_count=0,
        unsupported_count=1,
        conflicting_count=0,
    )
    assert citation_precision(ga) == 0.5
    assert citation_coverage(ga) == 0.5
    assert citation_recall(ga, {"ch1", "ch2"}) == 0.5
    assert citation_recall(ga, set()) == 1.0
    assert unsupported_claim_rate(ga) == 0.5
    zero_cite_ga = GroundedAnswer(
        raw_answer="Uncited factual claim.",
        formatted_answer="Uncited factual claim.",
        claims=[
            ClaimAttribution(
                claim=FactualClaim(claim_id="c1", text="Uncited factual claim.", sentence_index=0),
                status=ClaimSupportStatus.UNSUPPORTED,
                citations=[],
            )
        ],
        validation_report=CitationValidationReport(
            total_citations=0, valid_citations=0, citation_validity_rate=1.0
        ),
        evidence_coverage=0.0,
        supported_count=0,
        partially_supported_count=0,
        unsupported_count=1,
        conflicting_count=0,
    )
    assert citation_coverage(zero_cite_ga) == 0.0
    empty_ga = GroundedAnswer(
        raw_answer="",
        formatted_answer="",
        claims=[],
        validation_report=CitationValidationReport(
            total_citations=0, valid_citations=0, citation_validity_rate=1.0
        ),
        evidence_coverage=1.0,
        supported_count=0,
        partially_supported_count=0,
        unsupported_count=0,
        conflicting_count=0,
    )
    assert unsupported_claim_rate(empty_ga) == 0.0
    assert context_utilization(["some context"], "") == 0.0
    assert answer_correctness_score("alpha beta", "gamma delta") == 0.0
    assert completeness_score("anything", []) == 1.0
    assert conciseness_score("", ideal_max_words=10) == 0.0
    with pytest.raises(ValueError):
        conciseness_score("ok", ideal_max_words=0)
    assert abstention_accuracy([], []) == 0.0
    with pytest.raises(ValueError):
        abstention_accuracy([True], [True, False])
    assert hallucination_detection_metrics([False], [False]) == (0.0, 0.0)
    with pytest.raises(ValueError):
        hallucination_detection_metrics([True], [])
    assert contradiction_detection_rate([False], [False]) == 1.0


def test_phase4_evaluation_runner_export_and_benchmarks(tmp_path: Path) -> None:
    ds = build_phase4_eval_dataset(seed=42)
    assert ds.version == "4.1.0"
    assert len(ds.cases) == 32

    runner = Phase4EvaluationRunner()
    summary = runner.evaluate_system(
        "dummy",
        ds,
        lambda c: SystemEvalOutput(
            answer=c.expected_answer,
            abstained=c.expect_abstention,
            grounded=None,
            contradiction_detected=c.expect_contradiction,
            faithfulness_heuristic=1.0,
        ),
    )
    out_json = tmp_path / "eval.json"
    runner.export_json([summary], out_json)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["systems"][0]["abstention_accuracy"] == 1.0
    assert "| dummy |" in runner.render_markdown([summary])

    bench_summaries = run_phase4_benchmarks(seed=42, top_k=3)
    assert len(bench_summaries) == 5
    by_name = {s.system_name: s for s in bench_summaries}
    assert by_name["phase4_abstention"].mean_correctness > by_name["phase4_basic"].mean_correctness
    assert by_name["phase4_abstention"].contradiction_recall == 1.0
    unans_basic = next(
        d for d in by_name["phase4_basic"].diagnostics if d.case_id == "c11_unans_exoplanet"
    )
    unans_abs = next(
        d for d in by_name["phase4_abstention"].diagnostics if d.case_id == "c11_unans_exoplanet"
    )
    assert unans_basic.abstained is False
    assert unans_abs.abstained is True
    ambig_abs = next(
        d for d in by_name["phase4_abstention"].diagnostics if d.case_id == "c27_ambig_short"
    )
    assert ambig_abs.abstained is True and ambig_abs.expected_abstention is True
