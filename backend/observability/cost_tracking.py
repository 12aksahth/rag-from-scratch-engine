"""Explicitly configured token cost estimation (never invents pricing)."""

from __future__ import annotations

from backend.generation.models import ProviderPricing, TokenUsage


class CostCalculator:
    """Computes estimated cost ONLY when ProviderPricing is explicitly supplied."""

    @staticmethod
    def estimate_cost(
        usage: TokenUsage,
        pricing: ProviderPricing | None,
    ) -> float | None:
        if pricing is None:
            return None
        if usage.prompt_tokens is None and usage.completion_tokens is None:
            return None
        prompt_toks = usage.prompt_tokens or 0
        comp_toks = usage.completion_tokens or 0
        return (prompt_toks / 1000.0) * pricing.prompt_cost_per_1k + (
            comp_toks / 1000.0
        ) * pricing.completion_cost_per_1k
