"""Explainable heuristic and rule-based query router."""

from __future__ import annotations

from dataclasses import dataclass

from backend.intelligence.models import QueryAnalysis, QueryComplexity, QueryIntent, RoutingDecision

VALID_PHASE3_STRATEGIES = frozenset(
    {"dense", "sparse", "hybrid_weighted", "rrf", "graph", "multi_hop"}
)


@dataclass(frozen=True)
class RoutingRule:
    """Optional explicit routing rule overriding heuristic selection."""

    name: str
    intent: QueryIntent | None = None
    complexity: QueryComplexity | None = None
    strategy: str = "rrf"
    fallback_strategy: str = "dense"

    def __post_init__(self) -> None:
        if self.strategy not in VALID_PHASE3_STRATEGIES:
            raise ValueError(f"Unsupported routing strategy {self.strategy!r}.")
        if self.fallback_strategy not in VALID_PHASE3_STRATEGIES:
            raise ValueError(f"Unsupported fallback strategy {self.fallback_strategy!r}.")


class QueryRouter:
    """Routes analyzed queries to dense, sparse, hybrid/rrf, graph, or multi_hop."""

    def __init__(
        self,
        *,
        default_strategy: str = "rrf",
        fallback_strategy: str = "dense",
        rules: tuple[RoutingRule, ...] = (),
        enable_graph: bool = True,
        enable_multi_hop: bool = True,
    ) -> None:
        if default_strategy not in VALID_PHASE3_STRATEGIES:
            raise ValueError(f"Unsupported default_strategy {default_strategy!r}.")
        if fallback_strategy not in VALID_PHASE3_STRATEGIES:
            raise ValueError(f"Unsupported fallback_strategy {fallback_strategy!r}.")
        self.default_strategy = default_strategy
        self.fallback_strategy = fallback_strategy
        self.rules = rules
        self.enable_graph = enable_graph
        self.enable_multi_hop = enable_multi_hop

    def route(self, analysis: QueryAnalysis) -> RoutingDecision:
        """Select a retrieval strategy with confidence and fallback explanation."""
        for rule in self.rules:
            intent_ok = rule.intent is None or rule.intent == analysis.intent
            comp_ok = rule.complexity is None or rule.complexity == analysis.complexity
            if intent_ok and comp_ok:
                return RoutingDecision(
                    selected_strategy=rule.strategy,
                    fallback_strategy=rule.fallback_strategy,
                    confidence_heuristic=0.90,
                    reasons=[f"Matched explicit routing rule {rule.name!r}."],
                )

        reasons: list[str] = []
        if analysis.intent == QueryIntent.MULTI_HOP and self.enable_multi_hop:
            reasons.append("Multi-hop intent detected; routing to bounded multi_hop retrieval.")
            return RoutingDecision(
                selected_strategy="multi_hop",
                fallback_strategy="rrf",
                confidence_heuristic=0.82,
                reasons=reasons,
            )

        if (
            analysis.intent == QueryIntent.COMPARISON
            and len(analysis.entities) >= 2
            and self.enable_graph
        ):
            reasons.append(
                "Comparison query with >=2 named entities; routing to graph-augmented retrieval."
            )
            return RoutingDecision(
                selected_strategy="graph",
                fallback_strategy="rrf",
                confidence_heuristic=0.78,
                reasons=reasons,
            )

        if analysis.intent == QueryIntent.FACTUAL and len(analysis.entities) >= 1:
            reasons.append("Direct factual query with entity terms; routing to hybrid rrf.")
            return RoutingDecision(
                selected_strategy="rrf",
                fallback_strategy="sparse",
                confidence_heuristic=0.80,
                reasons=reasons,
            )

        if analysis.intent == QueryIntent.SEMANTIC or analysis.is_ambiguous:
            reasons.append("Semantic or ambiguous query; routing to dense/hybrid retrieval.")
            return RoutingDecision(
                selected_strategy="dense" if analysis.is_ambiguous else self.default_strategy,
                fallback_strategy=self.fallback_strategy,
                confidence_heuristic=0.72,
                reasons=reasons,
            )

        reasons.append(f"Default heuristic routing to {self.default_strategy!r}.")
        return RoutingDecision(
            selected_strategy=self.default_strategy,
            fallback_strategy=self.fallback_strategy,
            confidence_heuristic=0.75,
            reasons=reasons,
        )
