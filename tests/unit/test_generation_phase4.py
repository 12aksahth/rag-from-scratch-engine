"""Unit tests for Phase 4 generation engine: retry, fallback, local, structured, streaming."""

from __future__ import annotations

import pytest

from backend.chunking.models import Chunk
from backend.generation import (
    DeterministicLocalGenerator,
    FallbackGenerator,
    GenerationError,
    GenerationResult,
    LLMGenerator,
    ProviderAuthenticationError,
    ProviderRateLimitError,
    RetryPolicy,
    StructuredOutputError,
    StructuredOutputValidator,
    execute_with_retry,
    generate_structured,
    stream_generate,
)
from backend.vector_store.base import VectorSearchResult


class _StubGenerator(LLMGenerator):
    def __init__(self, outputs: list[str | Exception], name: str = "stub") -> None:
        self._outputs = list(outputs)
        self._name = name
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def model_name(self) -> str:
        return "stub-v1"

    @property
    def is_live_llm(self) -> bool:
        return False

    def generate(self, query: str, context: str, *, retrieved_results=()) -> GenerationResult:
        self.calls += 1
        item = self._outputs.pop(0) if len(self._outputs) > 1 else self._outputs[0]
        if isinstance(item, Exception):
            raise item
        return GenerationResult(
            answer=item, provider=self._name, model="stub-v1", is_live_llm=False
        )


def test_retry_policy_backoff_and_auth_no_retry() -> None:
    attempts = {"n": 0}

    def _flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ProviderRateLimitError("429")
        return "ok"

    res, retries = execute_with_retry(
        _flaky,
        policy=RetryPolicy(max_retries=3, base_delay_seconds=0.0, max_delay_seconds=0.0),
        sleep_fn=lambda _d: None,
    )
    assert res == "ok"
    assert retries == 2

    def _auth_fail() -> str:
        raise ProviderAuthenticationError("401")

    with pytest.raises(ProviderAuthenticationError):
        execute_with_retry(_auth_fail, policy=RetryPolicy(max_retries=3))


def test_fallback_local_structured_and_streaming() -> None:
    primary = _StubGenerator([GenerationError("down")], name="primary")
    backup = _StubGenerator(["backup answer"], name="backup")
    with pytest.raises(ValueError):
        FallbackGenerator([])
    fb_primary_ok = FallbackGenerator([_StubGenerator(["ok"], name="p1"), backup])
    assert fb_primary_ok.provider_name == "fallback(p1)"
    assert fb_primary_ok.model_name == "stub-v1"
    assert fb_primary_ok.is_live_llm is False
    assert fb_primary_ok.generate("q", "ctx").answer == "ok"

    fb = FallbackGenerator([primary, backup])
    fb_res = fb.generate("q", "ctx")
    assert fb_res.answer == "backup answer"
    assert fb_res.metadata["fallback_used"] is True

    chunk = Chunk(
        text="BM25 uses TF-IDF.",
        chunk_id="c1",
        doc_id="d1",
        chunk_index=0,
        start_char=0,
        end_char=17,
    )
    vs_res = VectorSearchResult(chunk=chunk, score=0.9, metric="cosine", rank=1, metadata={})
    local = DeterministicLocalGenerator()
    local_res = local.generate(
        "What is BM25?", "[Source 1] BM25 uses TF-IDF.", retrieved_results=[vs_res]
    )
    assert "[local-mock]" in local_res.answer

    # Structured output with 1 repair
    struct_gen = _StubGenerator(["not json", '{"answer": "ok", "confidence": 0.8}'])
    validator = StructuredOutputValidator({"answer": str, "confidence": (int, float)})
    parsed, repairs = generate_structured(
        struct_gen, "q", "ctx", validator=validator, max_repairs=1
    )
    assert parsed["answer"] == "ok"
    assert repairs == 1

    bad_gen = _StubGenerator(["still not json", "still broken"])
    with pytest.raises(StructuredOutputError):
        generate_structured(bad_gen, "q", "ctx", validator=validator, max_repairs=1)

    chunks = list(stream_generate(_StubGenerator(["abcdefghij"]), "q", "ctx", chunk_size_chars=4))
    assert [c.text for c in chunks] == ["abcd", "efgh", "ij"]
    assert chunks[-1].is_final is True

    # Edge cases: Fallback total failure, Local empty context/invalid args, Structured edge cases, Streaming edge cases
    with pytest.raises(GenerationError):
        FallbackGenerator([primary, _StubGenerator([GenerationError("also down")])]).generate(
            "q", "c"
        )

    with pytest.raises(ValueError):
        DeterministicLocalGenerator(model_name="   ")
    with pytest.raises(ValueError):
        local.generate("   ", "ctx")
    empty_ctx_res = local.generate("What is RAG?", "   ")
    assert "No source context provided" in empty_ctx_res.answer

    with pytest.raises(ValueError):
        StructuredOutputValidator({})
    fenced = '```json\n{"answer": "ok", "confidence": 0.9}\n```'
    assert validator.parse_and_validate(fenced)["answer"] == "ok"
    with pytest.raises(StructuredOutputError):
        validator.parse_and_validate("[1, 2, 3]")
    with pytest.raises(StructuredOutputError):
        validator.parse_and_validate('{"answer": "ok"}')
    with pytest.raises(StructuredOutputError):
        validator.parse_and_validate('{"answer": 123, "confidence": 0.9}')

    with pytest.raises(ValueError):
        list(stream_generate(_StubGenerator(["x"]), "q", "ctx", chunk_size_chars=0))
    empty_stream = list(stream_generate(_StubGenerator([""]), "q", "ctx", chunk_size_chars=4))
    assert len(empty_stream) == 1 and empty_stream[0].text == "" and empty_stream[0].is_final
