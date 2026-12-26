# Phase 3 Architecture — Advanced RAG & Intelligence Engine

```mermaid
flowchart TD
    Q["User Query"] --> QA["QueryAnalyzer (Intent, Complexity, Entities, Ambiguity)"]
    QA --> RW["QueryRewriter & QueryDecomposer"]
    RW --> RT["QueryRouter (dense | sparse | rrf | graph | multi_hop)"]
    RT --> RET["Multi-Strategy Retrieval (Adaptive | MultiQuery | MultiHop | KG)"]
    RET --> EXP["Parent-Child / Sentence-Window / Graph Expansion"]
    EXP --> CRAG["CorrectiveRAGController (Sufficiency Check + Bounded Retries)"]
    CRAG --> CTX["ContextPacker (Sanitization + Compression + MMR + Token Budget)"]
    CTX -->|"Insufficient & Abstain"| ABS["Explicit Abstention"]
    CTX -->|"Sufficient"| GEN["Phase 1/2 LLMGenerator -> AdvancedRAGResponse + Trace"]
```

## Design Principles

1. **Coherent End-to-End Orchestration**: `AdvancedRAGPipeline` coordinates all stages with typed models (`AdvancedRAGResponse`, `ExecutionTraceStep`, `ContextPackage`) and deterministic offline execution.
2. **Untrusted Data Boundary**: `ContextualCompressor` / `sanitize_untrusted_text` strips instruction-override lines from retrieved chunks before context packing.
3. **Bounded Execution**: Decomposer (`max_subquestions`), MultiQuery (`max_queries`), KnowledgeGraph (`max_hops`, `max_nodes`), MultiHop (`max_hops`, `max_attempts`, `max_elapsed_seconds`), and CorrectiveRAG (`max_retries`) all enforce hard upper bounds.
4. **Honest Heuristics**: Heuristic intent, routing, relation extraction, and sufficiency scores are explicitly labelled as heuristics, never calibrated probabilities or LLM outputs.
