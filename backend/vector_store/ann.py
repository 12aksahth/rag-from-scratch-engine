"""Educational Approximate Nearest-Neighbor (ANN) index using Random Hyperplane LSH.

NOTE: This is an educational multi-table Locality-Sensitive Hashing (LSH) index
built from scratch in NumPy. It is NOT intended to match production FAISS (IVF/HNSW)
throughput or recall at billion-scale.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backend.vector_store.math import VectorMathError, top_k_search


@dataclass(frozen=True)
class ANNComparisonResult:
    """Recall and latency comparison between LSH approximate search and exact search."""

    exact_indices: list[int]
    approx_indices: list[int]
    recall_at_k: float
    exact_latency_ms: float
    approx_latency_ms: float
    candidates_evaluated: int
    total_vectors: int


class LSHIndex:
    """Multi-table signed random-projection Locality-Sensitive Hashing index."""

    def __init__(
        self,
        *,
        num_tables: int = 8,
        num_bits: int = 8,
        seed: int = 42,
    ) -> None:
        if num_tables <= 0 or num_bits <= 0:
            raise ValueError("num_tables and num_bits must be positive integers.")
        self.num_tables = num_tables
        self.num_bits = num_bits
        self.seed = seed

        self._dimension: int | None = None
        self._vectors: NDArray[np.float32] | None = None
        self._projections: list[NDArray[np.float64]] = []
        self._tables: list[dict[int, list[int]]] = []

    @property
    def size(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[0])

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def _init_projections(self, dim: int) -> None:
        rng = np.random.default_rng(self.seed)
        self._projections = [
            rng.standard_normal(size=(dim, self.num_bits), dtype=np.float64)
            for _ in range(self.num_tables)
        ]
        self._tables = [{} for _ in range(self.num_tables)]
        self._dimension = dim

    @staticmethod
    def _bits_to_int(bits: NDArray[np.bool_]) -> int:
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        return val

    def _hash_matrix(self, mat: NDArray[np.float32], start_idx: int) -> None:
        mat64 = mat.astype(np.float64)
        for table_idx, proj in enumerate(self._projections):
            signs = (mat64 @ proj) >= 0.0
            table = self._tables[table_idx]
            for local_i, row_bits in enumerate(signs):
                bucket_key = self._bits_to_int(row_bits)
                table.setdefault(bucket_key, []).append(start_idx + local_i)

    def build(self, vectors: ArrayLike) -> None:
        """Build the LSH index from scratch for a 2D array of vectors."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.size == 0:
            self._vectors = None
            self._dimension = None
            self._projections = []
            self._tables = []
            return
        if arr.ndim != 2:
            raise VectorMathError(f"Expected 2D vectors array, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise VectorMathError("Vectors contain NaN or Inf values.")

        self._init_projections(arr.shape[1])
        self._vectors = arr.copy()
        self._hash_matrix(self._vectors, start_idx=0)

    def add(self, vectors: ArrayLike) -> None:
        """Incrementally add vectors to the LSH index."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.size == 0:
            return
        if arr.ndim != 2:
            raise VectorMathError(f"Expected 2D vectors array, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise VectorMathError("Vectors contain NaN or Inf values.")

        if self._vectors is None:
            self.build(arr)
            return

        if arr.shape[1] != self._dimension:
            raise VectorMathError(
                f"Vector dimension {arr.shape[1]} does not match index dimension {self._dimension}."
            )
        start_idx = self._vectors.shape[0]
        self._vectors = np.vstack([self._vectors, arr]).astype(np.float32)
        self._hash_matrix(arr, start_idx=start_idx)

    def rebuild(self, *, seed: int | None = None) -> None:
        """Rebuild hash tables from stored vectors (optionally with a new random seed)."""
        if seed is not None:
            self.seed = seed
        if self._vectors is None:
            return
        self.build(self._vectors)

    def query_candidates(self, query_vec: ArrayLike) -> list[int]:
        """Return deduplicated candidate row indices from matching hash buckets."""
        if self._vectors is None or self._dimension is None:
            return []
        q = np.asarray(query_vec, dtype=np.float64).reshape(-1)
        if q.shape[0] != self._dimension:
            raise VectorMathError(
                f"Query dimension {q.shape[0]} does not match index dimension {self._dimension}."
            )

        candidates: set[int] = set()
        for table_idx, proj in enumerate(self._projections):
            bits = (q @ proj) >= 0.0
            key = self._bits_to_int(bits)
            candidates.update(self._tables[table_idx].get(key, ()))
        return sorted(candidates)

    def query(
        self,
        query_vec: ArrayLike,
        *,
        top_k: int = 5,
        metric: str = "cosine",
        fallback_to_exact: bool = True,
    ) -> list[tuple[int, float]]:
        """Query approximate nearest neighbors and rank candidate matches."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if self._vectors is None:
            return []

        candidate_ids = self.query_candidates(query_vec)
        if not candidate_ids:
            if not fallback_to_exact:
                return []
            return top_k_search(query_vec, self._vectors, k=top_k, metric=metric)

        sub_mat = self._vectors[candidate_ids]
        local_ranked = top_k_search(query_vec, sub_mat, k=top_k, metric=metric)
        return [(candidate_ids[local_idx], score) for local_idx, score in local_ranked]

    def compare_with_exact(
        self,
        query_vec: ArrayLike,
        *,
        top_k: int = 5,
        metric: str = "cosine",
    ) -> ANNComparisonResult:
        """Compare LSH approximate results against exact nearest-neighbor search."""
        if self._vectors is None:
            return ANNComparisonResult(
                exact_indices=[],
                approx_indices=[],
                recall_at_k=1.0,
                exact_latency_ms=0.0,
                approx_latency_ms=0.0,
                candidates_evaluated=0,
                total_vectors=0,
            )

        t0 = time.perf_counter()
        exact = top_k_search(query_vec, self._vectors, k=top_k, metric=metric)
        exact_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        candidates = self.query_candidates(query_vec)
        approx = self.query(query_vec, top_k=top_k, metric=metric, fallback_to_exact=False)
        approx_ms = (time.perf_counter() - t1) * 1000.0

        exact_ids = [idx for idx, _ in exact]
        approx_ids = [idx for idx, _ in approx]
        recall = len(set(exact_ids) & set(approx_ids)) / len(exact_ids) if exact_ids else 1.0
        return ANNComparisonResult(
            exact_indices=exact_ids,
            approx_indices=approx_ids,
            recall_at_k=recall,
            exact_latency_ms=exact_ms,
            approx_latency_ms=approx_ms,
            candidates_evaluated=len(candidates),
            total_vectors=self.size,
        )
