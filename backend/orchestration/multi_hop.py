"""Bounded multi-hop retrieval with cycle/duplicate detection and time limits."""

from __future__ import annotations

import time

from backend.intelligence.decomposer import QueryDecomposer
from backend.intelligence.models import DecompositionResult
from backend.orchestration.models import HopEvidence, MultiHopResult
from backend.retrieval.filters import FilterExpression
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid import HybridRetriever
from backend.vector_store.base import VectorSearchResult


class MultiHopRetriever:
    """Executes bounded iterative retrieval across decomposed subquestions."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        decomposer: QueryDecomposer | None = None,
        max_hops: int = 4,
        max_attempts: int = 6,
        max_elapsed_seconds: float = 5.0,
    ) -> None:
        if max_hops <= 0 or max_attempts <= 0 or max_elapsed_seconds <= 0:
            raise ValueError("max_hops, max_attempts, and max_elapsed_seconds must be positive.")
        self.retriever = retriever
        self.decomposer = decomposer if decomposer is not None else QueryDecomposer()
        self.max_hops = max_hops
        self.max_attempts = max_attempts
        self.max_elapsed_seconds = max_elapsed_seconds

    def retrieve(
        self,
        query: str,
        *,
        decomposition: DecompositionResult | None = None,
        top_k_per_hop: int = 3,
        final_top_k: int = 5,
        strategy: str = "rrf",
        metadata_filter: FilterExpression | None = None,
    ) -> MultiHopResult:
        """Run bounded multi-hop retrieval and merge evidence via RRF."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_k_per_hop <= 0 or final_top_k <= 0:
            raise ValueError("top_k_per_hop and final_top_k must be positive integers.")

        decomp = decomposition if decomposition is not None else self.decomposer.decompose(query)
        if decomp.cycle_detected:
            return MultiHopResult(
                hops=[],
                merged_results=[],
                completed_all_hops=False,
                stopped_reason="cycle_detected_in_decomposition",
            )

        t_start = time.perf_counter()
        hops: list[HopEvidence] = []
        ranked_lists: list[list[VectorSearchResult]] = []
        seen_queries: set[str] = set()
        attempts = 0
        stopped_reason = "completed"

        for hop_idx, sq in enumerate(decomp.subquestions):
            if hop_idx >= self.max_hops:
                stopped_reason = "max_hops_reached"
                break
            if attempts >= self.max_attempts:
                stopped_reason = "max_attempts_reached"
                break
            if (time.perf_counter() - t_start) > self.max_elapsed_seconds:
                stopped_reason = "time_limit_exceeded"
                break

            q_norm = sq.text.strip().lower()
            if q_norm in seen_queries:
                continue
            seen_queries.add(q_norm)

            attempts += 1
            res = self.retriever.retrieve(
                sq.text,
                strategy=strategy,
                top_k=top_k_per_hop,
                metadata_filter=metadata_filter,
            )
            hops.append(
                HopEvidence(
                    hop_index=hop_idx,
                    sub_id=sq.sub_id,
                    query=sq.text,
                    results=res,
                )
            )
            if res:
                ranked_lists.append(res)

        merged = (
            reciprocal_rank_fusion(ranked_lists, k=60, top_k=final_top_k) if ranked_lists else []
        )
        for item in merged:
            item.metadata["multi_hop_count"] = len(hops)

        return MultiHopResult(
            hops=hops,
            merged_results=merged,
            completed_all_hops=(stopped_reason == "completed"),
            stopped_reason=stopped_reason,
            contradictions_detected=[],
        )
