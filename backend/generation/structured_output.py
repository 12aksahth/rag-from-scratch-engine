"""Validated structured JSON output generation with bounded repair attempts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from backend.generation.base import LLMGenerator
from backend.generation.models import StructuredOutputError
from backend.vector_store.base import VectorSearchResult


class StructuredOutputValidator:
    """Validates JSON syntax and required key/type schema."""

    def __init__(self, required_fields: Mapping[str, type | tuple[type, ...]]) -> None:
        if not required_fields:
            raise ValueError("required_fields must not be empty.")
        self.required_fields = dict(required_fields)

    def parse_and_validate(self, raw_text: str) -> dict[str, Any]:
        """Extract JSON object from `raw_text` and validate required fields and types."""
        text = raw_text.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(f"Invalid JSON output: {exc}") from exc

        if not isinstance(parsed, dict):
            raise StructuredOutputError(
                f"Expected top-level JSON object, got {type(parsed).__name__}."
            )

        for field_name, expected_type in self.required_fields.items():
            if field_name not in parsed:
                raise StructuredOutputError(f"Missing required field {field_name!r}.")
            if not isinstance(parsed[field_name], expected_type):
                raise StructuredOutputError(
                    f"Field {field_name!r} has type {type(parsed[field_name]).__name__}, "
                    f"expected {expected_type}."
                )
        return parsed


def generate_structured(
    generator: LLMGenerator,
    query: str,
    context: str,
    *,
    validator: StructuredOutputValidator,
    retrieved_results: Sequence[VectorSearchResult] = (),
    max_repairs: int = 1,
) -> tuple[dict[str, Any], int]:
    """Generate and validate structured JSON with bounded repair attempts.

    Returns (validated_dict, repair_attempts_used).
    """
    if max_repairs < 0:
        raise ValueError("max_repairs must be non-negative.")

    schema_desc = ", ".join(validator.required_fields.keys())
    current_query = f"{query}\nRespond ONLY with valid JSON containing keys: {schema_desc}."
    last_error = ""

    for attempt in range(max_repairs + 1):
        res = generator.generate(
            current_query if attempt == 0 else f"{current_query}\nFix error: {last_error}",
            context,
            retrieved_results=retrieved_results,
        )
        try:
            return validator.parse_and_validate(res.answer), attempt
        except StructuredOutputError as exc:
            last_error = str(exc)

    raise StructuredOutputError(
        f"Structured output validation failed after {max_repairs + 1} attempts: {last_error}"
    )
