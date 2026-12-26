"""Output validation checking secret disclosure, citations, and bounded length."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.grounding.models import CitationValidationReport
from backend.grounding.validator import CitationValidator
from backend.security.secret_scanner import SecretFinding, SecretScanner
from backend.vector_store.base import VectorSearchResult


@dataclass(frozen=True)
class OutputValidationResult:
    """Validation status of a generated answer."""

    is_safe: bool
    sanitized_output: str
    secret_findings: list[SecretFinding] = field(default_factory=list)
    citation_report: CitationValidationReport | None = None
    issues: list[str] = field(default_factory=list)


class OutputValidator:
    """Validates generated outputs for secret leakage and citation integrity."""

    def __init__(self, *, max_output_chars: int = 16000) -> None:
        if max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer.")
        self.max_output_chars = max_output_chars
        self._secret_scanner = SecretScanner()
        self._citation_validator = CitationValidator()

    def validate(
        self,
        answer: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
        require_valid_citations: bool = True,
    ) -> OutputValidationResult:
        if not isinstance(answer, str):
            raise ValueError(f"Expected str answer, got {type(answer).__name__}.")

        issues: list[str] = []
        secret_findings = self._secret_scanner.scan(answer)
        sanitized = self._secret_scanner.redact(answer) if secret_findings else answer
        if secret_findings:
            issues.append(f"secret_disclosure_detected ({len(secret_findings)})")

        if len(sanitized) > self.max_output_chars:
            issues.append(f"output_exceeds_max_chars ({len(sanitized)} > {self.max_output_chars})")
            sanitized = sanitized[: self.max_output_chars]

        citation_report = self._citation_validator.validate(sanitized, retrieved_results)
        if require_valid_citations and citation_report.citation_validity_rate < 1.0:
            issues.append("invalid_or_unknown_citations")

        return OutputValidationResult(
            is_safe=len(issues) == 0,
            sanitized_output=sanitized,
            secret_findings=secret_findings,
            citation_report=citation_report,
            issues=issues,
        )
