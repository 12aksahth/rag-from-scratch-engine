"""Token-budget-aware context packer with redundancy detection and coverage estimation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from backend.context.compressor import ContextualCompressor
from backend.context.mmr import mmr_select
from backend.context.models import ContextItemDecision, ContextPackage
from backend.retrieval.bm25 import SimpleTokenizer
from backend.retrieval.retriever import format_grounded_context
from backend.vector_store.base import VectorSearchResult


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token count estimate (~4 chars/token, min 1 for non-empty)."""
    if not text or not text.strip():
        return 0
    return max(1, math.ceil(len(text) / 4))


class ContextPacker:
    """Compresses, diversifies (MMR), deduplicates, and packs context within a token budget."""

    def __init__(
        self,
        *,
        max_tokens: int = 1200,
        mmr_lambda: float = 0.7,
        redundancy_threshold: float = 0.85,
        compressor: ContextualCompressor | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer.")
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be in [0.0, 1.0].")
        if not 0.0 <= redundancy_threshold <= 1.0:
            raise ValueError("redundancy_threshold must be in [0.0, 1.0].")
        self.max_tokens = max_tokens
        self.mmr_lambda = mmr_lambda
        self.redundancy_threshold = redundancy_threshold
        self.compressor = compressor if compressor is not None else ContextualCompressor()
        self._tokenizer = SimpleTokenizer()

    def pack(
        self,
        query: str,
        candidates: Sequence[VectorSearchResult],
        *,
        max_tokens: int | None = None,
        top_k: int | None = None,
    ) -> ContextPackage:
        """Compress, MMR-rank, filter redundancy, and pack within token budget."""
        budget = max_tokens if max_tokens is not None else self.max_tokens
        if budget <= 0:
            raise ValueError("max_tokens must be a positive integer.")

        if not candidates:
            return ContextPackage(
                formatted_context="",
                selected_results=[],
                decisions=[],
                total_tokens_used=0,
                token_budget=budget,
                evidence_coverage=0.0,
                stripped_injection_lines=0,
            )

        compressed, stripped_count = self.compressor.compress(query, candidates)
        limit = top_k if top_k is not None else len(compressed)
        mmr_ranked = mmr_select(compressed, top_k=limit, lambda_param=self.mmr_lambda)

        selected: list[VectorSearchResult] = []
        selected_token_sets: list[set[str]] = []
        decisions: list[ContextItemDecision] = []
        tokens_used = 0
        seen_ids: set[str] = set()

        for item, mmr_score in mmr_ranked:
            cid = item.chunk.chunk_id
            est_toks = estimate_tokens(item.chunk.text)
            if cid in seen_ids:
                decisions.append(
                    ContextItemDecision(
                        chunk_id=cid,
                        selected=False,
                        reason="duplicate_chunk_id",
                        estimated_tokens=est_toks,
                        relevance_score=item.score,
                        mmr_score=mmr_score,
                    )
                )
                continue
            seen_ids.add(cid)

            cand_tokens = set(self._tokenizer.tokenize(item.chunk.text))
            is_redundant = False
            for sel_toks in selected_token_sets:
                union = cand_tokens | sel_toks
                sim = len(cand_tokens & sel_toks) / len(union) if union else 0.0
                if sim >= self.redundancy_threshold:
                    is_redundant = True
                    break

            if is_redundant:
                decisions.append(
                    ContextItemDecision(
                        chunk_id=cid,
                        selected=False,
                        reason=f"redundant_with_selected (jaccard>={self.redundancy_threshold:.2f})",
                        estimated_tokens=est_toks,
                        relevance_score=item.score,
                        mmr_score=mmr_score,
                    )
                )
                continue

            if tokens_used + est_toks > budget:
                decisions.append(
                    ContextItemDecision(
                        chunk_id=cid,
                        selected=False,
                        reason=f"exceeds_token_budget ({tokens_used + est_toks} > {budget})",
                        estimated_tokens=est_toks,
                        relevance_score=item.score,
                        mmr_score=mmr_score,
                    )
                )
                continue

            tokens_used += est_toks
            selected_token_sets.append(cand_tokens)
            selected.append(
                VectorSearchResult(
                    chunk=item.chunk,
                    score=item.score,
                    metric=item.metric,
                    rank=len(selected) + 1,
                    metadata=dict(item.metadata),
                )
            )
            decisions.append(
                ContextItemDecision(
                    chunk_id=cid,
                    selected=True,
                    reason="selected_within_budget",
                    estimated_tokens=est_toks,
                    relevance_score=item.score,
                    mmr_score=mmr_score,
                )
            )

        q_tokens = set(self._tokenizer.tokenize(query))
        covered_tokens = set().union(*selected_token_sets) if selected_token_sets else set()
        coverage = len(q_tokens & covered_tokens) / len(q_tokens) if q_tokens else 0.0

        return ContextPackage(
            formatted_context=format_grounded_context(selected),
            selected_results=selected,
            decisions=decisions,
            total_tokens_used=tokens_used,
            token_budget=budget,
            evidence_coverage=coverage,
            stripped_injection_lines=stripped_count,
        )
