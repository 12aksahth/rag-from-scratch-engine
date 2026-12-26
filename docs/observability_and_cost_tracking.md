# Observability & Cost Tracking

Implemented in `backend/observability/`:

- **`PipelineTracer`**: Captures `query_id`, `execution_id`, stage latencies (`retrieval`, `generation`, `verification`, `total`), provider/model, `TokenUsage`, `retry_count`, `failure_stage`, `citation_validity_rate`, and `abstained`.
- **`InMemoryEventRecorder` & `LoggingEventRecorder`**: Automatically redact credential patterns before storing or logging `ObservabilityEvent`s, and avoid logging raw prompts.
- **`CostCalculator`**: Computes `estimated_cost` **only** when `ProviderPricing` is explicitly supplied; returns `None` otherwise (never invents pricing or token counts).
