# Phase 4 Architecture — Generation, Evaluation & Security Engine

```mermaid
flowchart TD
    Q["User Query"] --> IV["InputValidator & Direct Injection Check"]
    IV -->|"Blocked"| ABS["Abstain + Emit Security Event"]
    IV -->|"Safe"| P3["Phase 3 AdvancedRAGPipeline (Analyze, Route, Retrieve, Compress, MMR)"]
    P3 --> ISO["wrap_untrusted_context() (<UNTRUSTED_EVIDENCE>)"]
    ISO --> VER["VerificationLoop (Draft -> Claims -> Citations -> Revise -> Abstain)"]
    VER --> OUT["OutputValidator (Secret Redaction + Citation Check + PII Policy)"]
    OUT --> OBS["PipelineTracer -> InMemory / Logging EventRecorder"]
```

## Integration with Phases 1–3
- `Phase4RAGPipeline` composes `AdvancedRAGPipeline` (Phase 3), `HybridRetriever` / `VectorStore` (Phase 2), and `LLMGenerator` / `SourceReference` (Phase 1) without altering any existing Phase 1–3 signatures.
