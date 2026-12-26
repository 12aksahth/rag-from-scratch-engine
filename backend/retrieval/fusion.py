"""Rank and score fusion algorithms implemented from scratch: RRF and weighted min-max."""

from __future__ import annotations

from collections.abc import Sequence

from backend.vector_store.base import VectorSearchResult


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[VectorSearchResult]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[VectorSearchResult]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion.

    Formula:
        RRF(d) = sum_{i} 1 / (k + rank_i(d))

    where rank_i(d) is the 1-indexed rank of document d in list i.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be a positive integer.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer when provided.")

    if not ranked_lists:
        return []

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    source_ranks: dict[str, dict[int, int]] = {}
    chunks_by_id: dict[str, VectorSearchResult] = {}

    for list_idx, results in enumerate(ranked_lists):
        seen_in_list: set[str] = set()
        for pos, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)

            rank_val = item.rank if item.rank > 0 else pos
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank_val)
            best_rank[cid] = min(best_rank.get(cid, rank_val), rank_val)
            source_ranks.setdefault(cid, {})[list_idx] = rank_val
            if cid not in chunks_by_id:
                chunks_by_id[cid] = item

    if not scores:
        return []

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], best_rank[cid], cid),
    )
    if top_k is not None:
        ordered_ids = ordered_ids[:top_k]

    fused: list[VectorSearchResult] = []
    for new_rank, cid in enumerate(ordered_ids, start=1):
        rep = chunks_by_id[cid]
        meta = dict(rep.chunk.metadata)
        meta["fusion_method"] = "rrf"
        meta["rrf_k"] = k
        meta["source_ranks"] = source_ranks[cid]
        fused.append(
            VectorSearchResult(
                chunk=rep.chunk,
                score=scores[cid],
                metric="rrf",
                rank=new_rank,
                metadata=meta,
            )
        )
    return fused


def _normalize_list_scores(results: Sequence[VectorSearchResult]) -> dict[str, float]:
    """Min-max normalize a ranked list's scores into [0.0, 1.0] (higher is better)."""
    if not results:
        return {}
    raw: dict[str, float] = {}
    is_distance = False
    for item in results:
        cid = item.chunk.chunk_id
        if cid not in raw:
            raw[cid] = float(item.score)
            if item.metric.strip().lower() == "euclidean":
                is_distance = True

    vals = list(raw.values())
    min_v = min(vals)
    max_v = max(vals)
    span = max_v - min_v

    normalized: dict[str, float] = {}
    for cid, val in raw.items():
        if span <= 1e-12:
            normalized[cid] = 1.0
        elif is_distance:
            normalized[cid] = (max_v - val) / span
        else:
            normalized[cid] = (val - min_v) / span
    return normalized


def weighted_score_fusion(
    ranked_lists: Sequence[Sequence[VectorSearchResult]],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[VectorSearchResult]:
    """Fuse ranked lists using per-list min-max normalization and weighted summation."""
    if not ranked_lists:
        return []
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer when provided.")

    n_lists = len(ranked_lists)
    if weights is None:
        resolved_weights = [1.0 / n_lists] * n_lists
    else:
        if len(weights) != n_lists:
            raise ValueError(
                f"weights length ({len(weights)}) must match ranked_lists length ({n_lists})."
            )
        if any(w < 0 for w in weights):
            raise ValueError("Fusion weights must be non-negative.")
        total_w = sum(weights)
        if total_w <= 0.0:
            raise ValueError("At least one fusion weight must be positive.")
        resolved_weights = [w / total_w for w in weights]

    combined_scores: dict[str, float] = {}
    source_scores: dict[str, dict[int, float]] = {}
    chunks_by_id: dict[str, VectorSearchResult] = {}

    for list_idx, results in enumerate(ranked_lists):
        norm_map = _normalize_list_scores(results)
        weight = resolved_weights[list_idx]
        for item in results:
            cid = item.chunk.chunk_id
            if cid not in chunks_by_id:
                chunks_by_id[cid] = item
        for cid, norm_score in norm_map.items():
            combined_scores[cid] = combined_scores.get(cid, 0.0) + weight * norm_score
            source_scores.setdefault(cid, {})[list_idx] = norm_score

    if not combined_scores:
        return []

    ordered_ids = sorted(
        combined_scores.keys(),
        key=lambda cid: (-combined_scores[cid], cid),
    )
    if top_k is not None:
        ordered_ids = ordered_ids[:top_k]

    fused: list[VectorSearchResult] = []
    for rank, cid in enumerate(ordered_ids, start=1):
        rep = chunks_by_id[cid]
        meta = dict(rep.chunk.metadata)
        meta["fusion_method"] = "weighted_minmax"
        meta["normalized_source_scores"] = source_scores[cid]
        fused.append(
            VectorSearchResult(
                chunk=rep.chunk,
                score=combined_scores[cid],
                metric="hybrid_weighted",
                rank=rank,
                metadata=meta,
            )
        )
    return fused
