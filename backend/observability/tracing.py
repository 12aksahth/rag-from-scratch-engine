"""Pipeline tracer capturing stage timings, token usage, retries, and validation status."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from backend.generation.models import ProviderPricing, TokenUsage
from backend.observability.cost_tracking import CostCalculator
from backend.observability.events import EventRecorder, InMemoryEventRecorder, ObservabilityEvent


@dataclass(frozen=True)
class PipelineTraceRecord:
    """Complete observability record for one Phase 4 pipeline execution."""

    query_id: str
    execution_id: str
    retrieval_duration_ms: float
    generation_duration_ms: float
    verification_duration_ms: float
    total_duration_ms: float
    provider: str
    model: str
    token_usage: TokenUsage
    retry_count: int
    estimated_cost: float | None = None
    failure_stage: str | None = None
    citation_validity_rate: float = 1.0
    abstained: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)


class PipelineTracer:
    """Creates and emits structured trace records without logging raw secrets or prompts."""

    def __init__(
        self,
        *,
        recorder: EventRecorder | None = None,
        pricing: ProviderPricing | None = None,
    ) -> None:
        self.recorder: EventRecorder = recorder if recorder is not None else InMemoryEventRecorder()
        self.pricing = pricing

    def emit(self, record: PipelineTraceRecord) -> None:
        cost = (
            record.estimated_cost
            if record.estimated_cost is not None
            else CostCalculator.estimate_cost(record.token_usage, self.pricing)
        )
        event = ObservabilityEvent(
            event_type="phase4_pipeline_execution",
            query_id=record.query_id,
            execution_id=record.execution_id,
            timestamp_utc=datetime.now(UTC).isoformat(),
            data={
                "retrieval_duration_ms": round(record.retrieval_duration_ms, 3),
                "generation_duration_ms": round(record.generation_duration_ms, 3),
                "verification_duration_ms": round(record.verification_duration_ms, 3),
                "total_duration_ms": round(record.total_duration_ms, 3),
                "provider": record.provider,
                "model": record.model,
                "prompt_tokens": record.token_usage.prompt_tokens,
                "completion_tokens": record.token_usage.completion_tokens,
                "total_tokens": record.token_usage.total_tokens,
                "estimated_cost": cost,
                "retry_count": record.retry_count,
                "failure_stage": record.failure_stage,
                "citation_validity_rate": record.citation_validity_rate,
                "abstained": record.abstained,
                "metrics": record.metrics,
            },
        )
        self.recorder.record(event)

    @staticmethod
    def new_ids() -> tuple[str, str]:
        return f"qry_{uuid.uuid4().hex[:12]}", f"exe_{uuid.uuid4().hex[:12]}"
