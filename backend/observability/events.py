"""Structured observability events and pluggable secret-redacting recorders."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from backend.security.secret_scanner import redact_secrets


@dataclass(frozen=True)
class ObservabilityEvent:
    """Structured pipeline event with secret-safe payload."""

    event_type: str
    query_id: str
    execution_id: str
    timestamp_utc: str
    data: dict[str, Any] = field(default_factory=dict)


class EventRecorder(ABC):
    """Abstract sink for structured observability events."""

    @abstractmethod
    def record(self, event: ObservabilityEvent) -> None:
        """Record an observability event."""


def _sanitize_dict(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, str):
            cleaned[k] = redact_secrets(v)
        elif isinstance(v, dict):
            cleaned[k] = _sanitize_dict(v)
        else:
            cleaned[k] = v
    return cleaned


class InMemoryEventRecorder(EventRecorder):
    """Bounded in-memory event recorder for tests and diagnostics."""

    def __init__(self, *, max_events: int = 1000) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be a positive integer.")
        self.max_events = max_events
        self._events: list[ObservabilityEvent] = []

    def record(self, event: ObservabilityEvent) -> None:
        sanitized = ObservabilityEvent(
            event_type=event.event_type,
            query_id=event.query_id,
            execution_id=event.execution_id,
            timestamp_utc=event.timestamp_utc,
            data=_sanitize_dict(event.data),
        )
        if len(self._events) >= self.max_events:
            self._events.pop(0)
        self._events.append(sanitized)

    @property
    def events(self) -> list[ObservabilityEvent]:
        return list(self._events)

    def clear(self) -> None:
        self._events.clear()


class LoggingEventRecorder(EventRecorder):
    """Structured JSON logger emitting secret-redacted events via Python logging."""

    def __init__(self, logger_name: str = "rag.observability") -> None:
        self._logger = logging.getLogger(logger_name)

    def record(self, event: ObservabilityEvent) -> None:
        payload = {
            "event_type": event.event_type,
            "query_id": event.query_id,
            "execution_id": event.execution_id,
            "timestamp_utc": event.timestamp_utc,
            "data": _sanitize_dict(event.data),
        }
        self._logger.info(json.dumps(payload, default=str))
