# Generation Engine

Implemented in `backend/generation/`:

- **Retry Policy** (`retry.py`): `execute_with_retry()` applies bounded exponential backoff with deterministic jitter on `ProviderRateLimitError`, `ProviderTimeoutError`, and `ConnectionError`, while never retrying `ProviderAuthenticationError`.
- **Fallback Provider** (`fallback.py`): `FallbackGenerator` tries ordered `LLMGenerator`s and records `prior_errors` and `fallback_used` metadata.
- **Local Model Adapter** (`local.py`): `LocalModelAdapter` ABC + `DeterministicLocalGenerator` for offline testing. Real local backends (e.g., `llama-cpp-python` or Ollama) subclass `LocalModelAdapter` and implement `_infer()`.
- **Structured Output** (`structured_output.py`): `StructuredOutputValidator` + `generate_structured()` validate JSON syntax and required key types with bounded `max_repairs`.
- **Streaming** (`streaming.py`): `stream_generate()` yields `StreamChunk` objects.
- **Synchronous Scope**: All generation APIs are synchronous; asynchronous generation (`agenerate`) is not implemented in Phase 4.
