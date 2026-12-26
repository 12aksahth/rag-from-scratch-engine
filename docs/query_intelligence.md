# Query Intelligence & Adaptive Routing

Implemented in `backend/intelligence/`:

- **`QueryAnalyzer`**: Classifies `QueryIntent` (`FACTUAL`, `SEMANTIC`, `COMPARISON`, `PROCEDURAL`, `MULTI_HOP`, `EXPLORATORY`), estimates `QueryComplexity` (`SIMPLE`, `MODERATE`, `COMPLEX`), extracts keywords/entities, computes information density, and flags ambiguity.
- **`QueryRewriter`**: Normalizes Unicode/whitespace, strips conversational filler, and generates keyword/entity-focused formulations while preserving `original_query`.
- **`QueryDecomposer`**: Splits compound/comparison/multi-hop questions into bounded `SubQuestion`s with dependency tracking and DFS cycle detection.
- **`HyDEGenerator`**: `DeterministicHyDEGenerator` (offline) and `LLMHyDEGenerator` (live) produce hypothetical passages strictly marked `is_hypothetical=True, is_citable_evidence=False`.
- **`QueryRouter`**: Evaluates explicit `RoutingRule`s or explainable heuristics to select `"dense"`, `"sparse"`, `"hybrid_weighted"`, `"rrf"`, `"graph"`, or `"multi_hop"` with a fallback strategy.
