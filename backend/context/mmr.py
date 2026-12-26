"""Maximal Marginal Relevance (MMR) implemented from scratch.

Objective:
    MMR = argmax_{d in R \\ S} [ lambda * rel(d) - (1 - lambda) * max_{s in S} sim(d, s) ]
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from backend.retrieval.bm25 import SimpleTokenizer
from backend.vector_store.base import VectorSearchResult
from backend.vector_store.math import cosine_similarity


def _jaccard_similarity(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    union = a_tokens | b_tokens
    return len(a_tokens & b_tokens) / len(union) if union else 0.0


def mmr_select(
    candidates: Sequence[VectorSearchResult],
    *,
    top_k: int,
    lambda_param: float = 0.7,
    embeddings: NDArray[np.float32] | None = None,
) -> list[tuple[VectorSearchResult, float]]:
    """Select `top_k` diverse candidates using Maximal Marginal Relevance.

    Returns list of (VectorSearchResult, mmr_score) tuples in selection order.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if (
        isinstance(lambda_param, bool)
        or not math.isfinite(lambda_param)
        or not 0.0 <= lambda_param <= 1.0
    ):
        raise ValueError("lambda_param must be a finite float in [0.0, 1.0].")
    if not candidates:
        return []

    if embeddings is not None and embeddings.shape[0] != len(candidates):
        raise ValueError("embeddings row count must match candidates length.")

    # Normalize relevance scores into [0.0, 1.0]
    raw_rels = [
        -c.score if c.metric.strip().lower() == "euclidean" else float(c.score) for c in candidates
    ]
    for val in raw_rels:
        if not math.isfinite(val):
            raise ValueError("Candidate relevance scores must be finite.")
    min_r, max_r = min(raw_rels), max(raw_rels)
    span = max_r - min_r
    norm_rels = [1.0 if span <= 1e-12 else (r - min_r) / span for r in raw_rels]

    tokenizer = SimpleTokenizer()
    token_sets = [set(tokenizer.tokenize(c.chunk.text)) for c in candidates]

    def _sim(i: int, j: int) -> float:
        if embeddings is not None:
            return max(0.0, cosine_similarity(embeddings[i], embeddings[j]))
        return _jaccard_similarity(token_sets[i], token_sets[j])

    selected_indices: list[int] = []
    selected_scores: list[float] = []
    remaining = list(range(len(candidates)))
    limit = min(top_k, len(candidates))

    while remaining and len(selected_indices) < limit:
        best_idx = -1
        best_mmr = -float("inf")

        for idx in remaining:
            rel = norm_rels[idx]
            if not selected_indices:
                redundancy = 0.0
            else:
                redundancy = max(_sim(idx, sel_idx) for sel_idx in selected_indices)
            mmr_val = lambda_param * rel - (1.0 - lambda_param) * redundancy

            if mmr_val > best_mmr + 1e-12 or (
                abs(mmr_val - best_mmr) <= 1e-12 and (best_idx == -1 or idx < best_idx)
            ):
                best_mmr = mmr_val
                best_idx = idx

        selected_indices.append(best_idx)
        selected_scores.append(best_mmr)
        remaining.remove(best_idx)

    return [
        (candidates[idx], score)
        for idx, score in zip(selected_indices, selected_scores, strict=True)
    ]
