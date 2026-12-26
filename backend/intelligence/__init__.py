"""Phase 3 Query Intelligence Engine: analysis, rewriting, decomposition, HyDE, and routing."""

from backend.intelligence.analyzer import QueryAnalyzer
from backend.intelligence.decomposer import QueryDecomposer
from backend.intelligence.hyde import (
    DeterministicHyDEGenerator,
    HyDEGenerator,
    LLMHyDEGenerator,
)
from backend.intelligence.models import (
    DecompositionResult,
    HyDEResult,
    QueryAnalysis,
    QueryComplexity,
    QueryIntent,
    QueryRewriteResult,
    RoutingDecision,
    SubQuestion,
)
from backend.intelligence.rewriter import QueryRewriter
from backend.intelligence.router import QueryRouter, RoutingRule

__all__ = [
    "DecompositionResult",
    "DeterministicHyDEGenerator",
    "HyDEGenerator",
    "HyDEResult",
    "LLMHyDEGenerator",
    "QueryAnalysis",
    "QueryAnalyzer",
    "QueryComplexity",
    "QueryDecomposer",
    "QueryIntent",
    "QueryRewriteResult",
    "QueryRewriter",
    "QueryRouter",
    "RoutingDecision",
    "RoutingRule",
    "SubQuestion",
]
