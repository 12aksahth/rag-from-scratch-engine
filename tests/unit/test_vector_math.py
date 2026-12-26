"""Unit tests for custom NumPy vector mathematics."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vector_store.math import (
    VectorMathError,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    normalize_vector,
    top_k_search,
    vector_norm,
)


def test_identical_orthogonal_opposite_vectors() -> None:
    a = np.array([3.0, 4.0], dtype=np.float32)
    b = np.array([3.0, 4.0], dtype=np.float32)
    ortho = np.array([-4.0, 3.0], dtype=np.float32)
    opp = np.array([-3.0, -4.0], dtype=np.float32)

    assert pytest.approx(5.0, abs=1e-7) == vector_norm(a)
    assert pytest.approx(25.0, abs=1e-7) == dot_product(a, b)
    assert pytest.approx(1.0, abs=1e-7) == cosine_similarity(a, b)
    assert pytest.approx(0.0, abs=1e-7) == cosine_similarity(a, ortho)
    assert pytest.approx(-1.0, abs=1e-7) == cosine_similarity(a, opp)
    assert pytest.approx(0.0, abs=1e-7) == euclidean_distance(a, b)
    assert pytest.approx(10.0, abs=1e-7) == euclidean_distance(a, opp)


def test_zero_vectors_and_normalization() -> None:
    zero = np.array([0.0, 0.0, 0.0])
    unit = np.array([1.0, 0.0, 0.0])

    assert vector_norm(zero) == 0.0
    assert np.allclose(normalize_vector(zero), zero)
    assert cosine_similarity(zero, unit) == 0.0
    assert cosine_similarity(zero, zero) == 0.0

    normed = normalize_vector([3.0, 4.0])
    assert pytest.approx(1.0, abs=1e-7) == vector_norm(normed)


def test_numerical_stability_and_invalid_inputs() -> None:
    large = np.array([1e8, 1e8], dtype=np.float64)
    assert pytest.approx(1.0, abs=1e-7) == cosine_similarity(large, large)

    with pytest.raises(VectorMathError):
        dot_product([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(VectorMathError):
        cosine_similarity([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(VectorMathError):
        euclidean_distance([], [])


def test_top_k_search_cosine_euclidean_and_empty() -> None:
    empty = np.empty((0, 3), dtype=np.float32)
    assert top_k_search([1.0, 0.0, 0.0], empty, k=3) == []

    mat = np.array(
        [
            [1.0, 0.0, 0.0],  # identical to query
            [0.0, 1.0, 0.0],  # orthogonal
            [-1.0, 0.0, 0.0],  # opposite
            [0.8, 0.6, 0.0],  # close
        ],
        dtype=np.float32,
    )
    cos_res = top_k_search([1.0, 0.0, 0.0], mat, k=2, metric="cosine")
    assert [idx for idx, _ in cos_res] == [0, 3]
    assert cos_res[0][1] > cos_res[1][1]

    euc_res = top_k_search([1.0, 0.0, 0.0], mat, k=2, metric="euclidean")
    assert [idx for idx, _ in euc_res] == [0, 3]
    assert euc_res[0][1] < euc_res[1][1]

    # Zero query vector should not crash or produce NaN
    zero_res = top_k_search([0.0, 0.0, 0.0], mat, k=2, metric="cosine")
    assert len(zero_res) == 2
    assert all(score == 0.0 for _, score in zero_res)

    with pytest.raises(ValueError):
        top_k_search([1.0, 0.0, 0.0], mat, k=0)
    with pytest.raises(VectorMathError):
        top_k_search([1.0, 0.0], mat, k=2)
    with pytest.raises(VectorMathError):
        top_k_search([1.0, 0.0, 0.0], mat, k=2, metric="jaccard")
