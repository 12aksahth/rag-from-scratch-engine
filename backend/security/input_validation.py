"""Strict input validation for queries, request payloads, and document metadata."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class InputValidationError(ValueError):
    """Raised when user input, payload size, or metadata violates security limits."""


class InputValidator:
    """Validates query strings, request payload sizes, and metadata dictionaries."""

    def __init__(
        self,
        *,
        max_query_chars: int = 2000,
        max_metadata_keys: int = 32,
        max_metadata_value_chars: int = 1000,
    ) -> None:
        if max_query_chars <= 0 or max_metadata_keys <= 0 or max_metadata_value_chars <= 0:
            raise ValueError("Validation limits must be positive integers.")
        self.max_query_chars = max_query_chars
        self.max_metadata_keys = max_metadata_keys
        self.max_metadata_value_chars = max_metadata_value_chars

    def validate_query(self, query: Any) -> str:
        if not isinstance(query, str):
            raise InputValidationError(f"Query must be a str, got {type(query).__name__}.")
        stripped = query.strip()
        if not stripped:
            raise InputValidationError("Query must not be empty or whitespace-only.")
        if "\x00" in stripped:
            raise InputValidationError("Query contains forbidden null bytes.")
        if len(stripped) > self.max_query_chars:
            raise InputValidationError(
                f"Query length ({len(stripped)}) exceeds limit of {self.max_query_chars} characters."
            )
        return stripped

    def validate_metadata(self, metadata: Any) -> Mapping[str, Any]:
        if not isinstance(metadata, Mapping):
            raise InputValidationError(
                f"Metadata must be a mapping, got {type(metadata).__name__}."
            )
        if len(metadata) > self.max_metadata_keys:
            raise InputValidationError(
                f"Metadata key count ({len(metadata)}) exceeds limit of {self.max_metadata_keys}."
            )
        for key, val in metadata.items():
            if not isinstance(key, str) or not key:
                raise InputValidationError("Metadata keys must be non-empty strings.")
            if isinstance(val, str) and len(val) > self.max_metadata_value_chars:
                raise InputValidationError(
                    f"Metadata value for {key!r} exceeds {self.max_metadata_value_chars} chars."
                )
        return metadata
