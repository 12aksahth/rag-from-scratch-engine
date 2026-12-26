"""Unit tests for LSH ANN index, evaluation metrics, and benchmark runner."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.evaluation import (
    QueryJudgment,
    RetrievalEvaluator,
    average_precision,
    dcg_at_k,
    hit_rate_at_k,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from backend.vector_store import LSHIndex, VectorMathError
from benchmarks.runner import run_benchmark_suite, run_lsh_scale_benchmarks


def test_lsh_index_build_add_rebuild_and_compare() -> None:
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(40, 16)).astype(np.float32)

    lsh = LSHIndex(num_tables=8, num_bits=4, seed=42)
    lsh.build(vecs[:30])
    assert lsh.size == 30
    lsh.add(vecs[30:])
    assert lsh.size == 40

    cmp = lsh.compare_with_exact(vecs[0], top_k=5, metric="cosine")
    assert cmp.total_vectors == 40
    assert 0.0 <= cmp.recall_at_k <= 1.0
    assert cmp.exact_indices[0] == 0

    lsh.rebuild(seed=99)
    res = lsh.query(vecs[0], top_k=3, fallback_to_exact=True)
    assert len(res) == 3

    with pytest.raises(VectorMathError):
        lsh.query_candidates(np.ones(8, dtype=np.float32))


def test_evaluation_metrics_against_manual_values() -> None:
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d2", "d4", "d5"}

    # Precision@3 = 1/3, Recall@3 = 1/3, Hit@3 = 1.0, RR = 1/2
    assert pytest.approx(1.0 / 3.0) == precision_at_k(retrieved, relevant, 3)
    assert pytest.approx(1.0 / 3.0) == recall_at_k(retrieved, relevant, 3)
    assert hit_rate_at_k(retrieved, relevant, 3) == 1.0
    assert pytest.approx(0.5) == reciprocal_rank(retrieved, relevant)
    assert pytest.approx(0.25) == mean_reciprocal_rank([retrieved, ["x"]], [relevant, relevant])

    # AP = (1/2 + 2/4) / 3 = 1/3
    assert pytest.approx(1.0 / 3.0) == average_precision(retrieved, relevant)
    assert pytest.approx(1.0 / 3.0) == mean_average_precision([retrieved], [relevant])

    # Graded DCG@3 with grades {"d1": 0, "d2": 2, "d3": 1}:
    # rank 2: (2^2 - 1)/log2(3), rank 3: (2^1 - 1)/log2(4)
    grades = {"d2": 2.0, "d3": 1.0}
    expected_dcg = 3.0 / math.log2(3.0) + 1.0 / math.log2(4.0)
    expected_idcg = 3.0 / math.log2(2.0) + 1.0 / math.log2(3.0)
    assert pytest.approx(expected_dcg, rel=1e-9) == dcg_at_k(retrieved, grades, 3)
    assert pytest.approx(expected_dcg / expected_idcg, rel=1e-9) == ndcg_at_k(retrieved, grades, 3)

    # Empty / missing handling
    assert precision_at_k([], relevant, 3) == 0.0
    assert recall_at_k(retrieved, set(), 3) == 0.0
    assert ndcg_at_k([], grades, 3) == 0.0

    evaluator = RetrievalEvaluator()
    report = evaluator.evaluate(
        [QueryJudgment(query_id="q1", query="test", relevant_ids=frozenset(relevant))],
        {"q1": retrieved},
        k=3,
    )
    assert report.to_dict()["num_queries"] == 1


def test_benchmark_smoke_execution() -> None:
    report = run_benchmark_suite(top_k=3, repetitions=1, warmup_runs=0)
    executed = [r for r in report.results if r.status == "EXECUTED"]
    assert len(executed) == 6
    assert report.dataset_size == 136

    scale_res = run_lsh_scale_benchmarks(
        dataset_sizes=(136,),
        lsh_configs=((8, 6), (16, 4)),
        top_k=3,
        repetitions=1,
        warmup_runs=0,
    )
    assert len(scale_res) == 2
    assert all(0.0 <= s.recall_at_k <= 1.0 for s in scale_res)
