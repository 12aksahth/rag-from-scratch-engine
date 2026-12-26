"""Vector mathematics implemented from first principles using NumPy."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

_EPS = 1e-12


class VectorMathError(ValueError):
    """Raised when vector shapes, dimensions, or metrics are invalid."""


def _as_1d_float64(vec: ArrayLike, name: str = "vector") -> NDArray[np.float64]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise VectorMathError(f"Expected 1D array for {name}, got shape {arr.shape}.")
    if arr.size == 0:
        raise VectorMathError(f"Vector {name!r} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise VectorMathError(f"Vector {name!r} contains NaN or Inf values.")
    return arr


def _validate_same_dim(a: NDArray[np.float64], b: NDArray[np.float64]) -> None:
    if a.shape != b.shape:
        raise VectorMathError(f"Vector dimension mismatch: {a.shape[0]} != {b.shape[0]}.")


def dot_product(a: ArrayLike, b: ArrayLike) -> float:
    """Compute the inner (dot) product of two 1D vectors."""
    va = _as_1d_float64(a, "a")
    vb = _as_1d_float64(b, "b")
    _validate_same_dim(va, vb)
    return float(np.sum(va * vb))


def vector_norm(v: ArrayLike) -> float:
    """Compute the L2 (Euclidean) norm of a 1D vector."""
    arr = _as_1d_float64(v, "v")
    return float(np.sqrt(np.sum(arr * arr)))


def normalize_vector(v: ArrayLike) -> NDArray[np.float64]:
    """Return the L2-normalized unit vector; returns a zero vector if norm is near zero."""
    arr = _as_1d_float64(v, "v")
    norm = vector_norm(arr)
    if norm <= _EPS:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / norm


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Compute cosine similarity in [-1.0, 1.0], returning 0.0 for zero vectors."""
    va = _as_1d_float64(a, "a")
    vb = _as_1d_float64(b, "b")
    _validate_same_dim(va, vb)

    norm_a = vector_norm(va)
    norm_b = vector_norm(vb)
    if norm_a <= _EPS or norm_b <= _EPS:
        return 0.0

    raw = dot_product(va, vb) / (norm_a * norm_b)
    return float(np.clip(raw, -1.0, 1.0))


def euclidean_distance(a: ArrayLike, b: ArrayLike) -> float:
    """Compute the L2 (Euclidean) distance between two 1D vectors."""
    va = _as_1d_float64(a, "a")
    vb = _as_1d_float64(b, "b")
    _validate_same_dim(va, vb)
    diff = va - vb
    return float(np.sqrt(np.sum(diff * diff)))


def top_k_search(
    query: ArrayLike,
    vectors: ArrayLike,
    k: int,
    *,
    metric: str = "cosine",
) -> list[tuple[int, float]]:
    """Rank rows in `vectors` against `query` and return top-K (index, score) pairs.

    For ``metric="cosine"``, scores are cosine similarities in [-1.0, 1.0] sorted
    descending (most similar first).
    For ``metric="dot"``, scores are raw inner products sorted descending.
    For ``metric="euclidean"``, scores are Euclidean distances in [0.0, inf) sorted
    ascending (closest first).
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    q = _as_1d_float64(query, "query")
    mat = np.asarray(vectors, dtype=np.float64)

    if mat.size == 0:
        return []
    if mat.ndim != 2:
        raise VectorMathError(f"Expected 2D matrix for vectors, got shape {mat.shape}.")
    if mat.shape[1] != q.shape[0]:
        raise VectorMathError(
            f"Dimension mismatch: query has {q.shape[0]} dims, matrix has {mat.shape[1]} dims."
        )
    if not np.all(np.isfinite(mat)):
        raise VectorMathError("Vector matrix contains NaN or Inf values.")

    metric_key = metric.strip().lower()
    if metric_key == "cosine":
        q_norm = vector_norm(q)
        if q_norm <= _EPS:
            scores = np.zeros(mat.shape[0], dtype=np.float64)
        else:
            row_norms = np.sqrt(np.sum(mat * mat, axis=1))
            dots = mat @ q
            denom = row_norms * q_norm
            scores = np.where(denom > _EPS, dots / denom, 0.0)
            scores = np.clip(scores, -1.0, 1.0)
        order = np.argsort(-scores, kind="mergesort")
    elif metric_key == "dot":
        scores = mat @ q
        order = np.argsort(-scores, kind="mergesort")
    elif metric_key == "euclidean":
        diffs = mat - q
        scores = np.sqrt(np.sum(diffs * diffs, axis=1))
        order = np.argsort(scores, kind="mergesort")
    else:
        raise VectorMathError(
            f"Unsupported similarity metric {metric!r}. Expected 'cosine', 'dot', or 'euclidean'."
        )

    limit = min(k, mat.shape[0])
    return [(int(idx), float(scores[idx])) for idx in order[:limit]]


def batch_top_k_search(
    queries: ArrayLike,
    vectors: ArrayLike,
    k: int,
    *,
    metric: str = "cosine",
) -> list[list[tuple[int, float]]]:
    """Vectorized top-K search for a 2D batch of query vectors (Q, D) against (N, D)."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    q_mat = np.asarray(queries, dtype=np.float64)
    if q_mat.ndim != 2 or q_mat.shape[0] == 0 or q_mat.shape[1] == 0:
        raise VectorMathError(f"Expected non-empty 2D queries matrix, got shape {q_mat.shape}.")
    if not np.all(np.isfinite(q_mat)):
        raise VectorMathError("Queries matrix contains NaN or Inf values.")

    mat = np.asarray(vectors, dtype=np.float64)
    if mat.size == 0:
        return [[] for _ in range(q_mat.shape[0])]
    if mat.ndim != 2:
        raise VectorMathError(f"Expected 2D matrix for vectors, got shape {mat.shape}.")
    if mat.shape[1] != q_mat.shape[1]:
        raise VectorMathError(
            f"Dimension mismatch: queries have {q_mat.shape[1]} dims, "
            f"vectors have {mat.shape[1]} dims."
        )
    if not np.all(np.isfinite(mat)):
        raise VectorMathError("Vector matrix contains NaN or Inf values.")

    metric_key = metric.strip().lower()
    if metric_key == "cosine":
        q_norms = np.sqrt(np.sum(q_mat * q_mat, axis=1, keepdims=True))
        v_norms = np.sqrt(np.sum(mat * mat, axis=1, keepdims=True)).T
        dots = q_mat @ mat.T
        denom = q_norms * v_norms
        score_mat = np.where(denom > _EPS, dots / denom, 0.0)
        score_mat = np.clip(score_mat, -1.0, 1.0)
        descending = True
    elif metric_key == "dot":
        score_mat = q_mat @ mat.T
        descending = True
    elif metric_key == "euclidean":
        q_sq = np.sum(q_mat * q_mat, axis=1, keepdims=True)
        v_sq = np.sum(mat * mat, axis=1, keepdims=True).T
        sq_dists = np.maximum(q_sq + v_sq - 2.0 * (q_mat @ mat.T), 0.0)
        score_mat = np.sqrt(sq_dists)
        descending = False
    else:
        raise VectorMathError(
            f"Unsupported similarity metric {metric!r}. Expected 'cosine', 'dot', or 'euclidean'."
        )

    limit = min(k, mat.shape[0])
    results: list[list[tuple[int, float]]] = []
    for row in score_mat:
        order = np.argsort(-row if descending else row, kind="mergesort")
        results.append([(int(idx), float(row[idx])) for idx in order[:limit]])
    return results
