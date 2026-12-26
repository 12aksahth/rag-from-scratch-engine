"""Unit tests for Phase 4 Observability & Cost Tracking."""

from __future__ import annotations

import logging

from backend.generation.models import ProviderPricing, TokenUsage
from backend.observability import (
    CostCalculator,
    InMemoryEventRecorder,
    LoggingEventRecorder,
    ObservabilityEvent,
    PipelineTracer,
    PipelineTraceRecord,
)


def test_cost_calculator_only_with_explicit_pricing() -> None:
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    assert CostCalculator.estimate_cost(usage, None) is None

    pricing = ProviderPricing(prompt_cost_per_1k=0.002, completion_cost_per_1k=0.006)
    cost = CostCalculator.estimate_cost(usage, pricing)
    assert cost == 0.005


def test_tracer_and_secret_redaction_in_events(caplog) -> None:
    recorder = InMemoryEventRecorder(max_events=2)
    pricing = ProviderPricing(prompt_cost_per_1k=0.001, completion_cost_per_1k=0.002)
    tracer = PipelineTracer(recorder=recorder, pricing=pricing)

    qid, eid = tracer.new_ids()
    tracer.emit(
        PipelineTraceRecord(
            query_id=qid,
            execution_id=eid,
            retrieval_duration_ms=1.5,
            generation_duration_ms=2.5,
            verification_duration_ms=2.5,
            total_duration_ms=4.0,
            provider="mock",
            model="m1",
            token_usage=TokenUsage(prompt_tokens=500, completion_tokens=500, total_tokens=1000),
            retry_count=0,
            metrics={"note": "leak sk-abcdefghijklmnop1234"},
        )
    )
    assert len(recorder.events) == 1
    assert "sk-" not in str(recorder.events[0].data)
    assert recorder.events[0].data["estimated_cost"] == 0.0015

    with caplog.at_level(logging.INFO):
        LoggingEventRecorder().record(
            ObservabilityEvent(
                "test", qid, eid, "2026-12-26T00:00:00Z", {"k": "sk-abcdefghijklmnop1234"}
            )
        )
    assert "sk-" not in caplog.text
