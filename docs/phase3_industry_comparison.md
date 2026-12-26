# Phase 3 Industry & Research Comparison

| Approach | Core Idea | Computational Cost | How Our Phase 3 Differs (Conceptual Reproduction) |
| :--- | :--- | :--- | :--- |
| **Self-RAG** (Asai et al.) | Trained LM emits reflection tokens (`[Retrieve]`, `[ISREL]`, `[ISSUP]`) | High (fine-tuned LM + beam scoring) | Uses deterministic `RetrievalQualityEvaluator` heuristics & `CorrectiveRAGController` rather than fine-tuned reflection tokens. |
| **CRAG** (Yan et al.) | Lightweight retrieval evaluator triggers web/corrective search | Medium (NLI evaluator + fallback search) | Uses bounded local retries over sparse/fallback strategies and abstains on insufficient evidence (no external web search). |
| **Adaptive RAG** (Jeong et al.) | Query complexity classifier routes between no-retrieval, single-step, multi-step | Medium (classifier + variable hops) | `QueryAnalyzer` + `QueryRouter` routes across dense, sparse, RRF, graph, and bounded `multi_hop` using explicit rules/heuristics. |
| **HyDE** (Gao et al.) | LLM generates hypothetical passage, embedded for dense search | 1 LLM call + 1 embed | `DeterministicHyDEGenerator` (offline) + `LLMHyDEGenerator` (optional), strictly flagged `is_citable_evidence=False`. |
| **RAPTOR** (Sarthi et al.) | Recursive clustering & LLM summarization tree | High (clustering + multi-level LLM summaries) | Not implemented as a clustering tree; instead we provide `ParentChildRetriever` and `SentenceWindowRetriever` for hierarchical/windowed context. |
| **GraphRAG** (Edge et al.) | LLM-extracted entity graph + community summaries | Very High (LLM extraction + community detection) | Uses deterministic `HeuristicRelationExtractor` + bounded BFS `KnowledgeGraph` with chunk provenance and conflict detection. |
| **Parent-Document / Sentence-Window** | Index small units (child/sentence), return larger parent/window | Low–Medium (extra index storage) | Implemented directly in `ParentChildRetriever` and `SentenceWindowRetriever` with deduplication and provenance. |
| **Contextual Retrieval** | Prepend/compress context to preserve relevance within token limits | Low–Medium | `ContextualCompressor` + `mmr_select` + `ContextPacker` with injection sanitization and per-item audit decisions. |
| **Multi-Hop RAG** | Iterative decomposition & retrieval across reasoning hops | $O(\text{hops} \times \text{retrieval})$ | `QueryDecomposer` + `MultiHopRetriever` with cycle detection, max hops/attempts/time, and RRF merging. |
