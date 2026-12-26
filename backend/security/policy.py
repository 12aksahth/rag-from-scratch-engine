"""Unified SecurityPolicy coordinating input, injection, secret, PII, and output checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.security.injection_detection import InjectionFinding, PromptInjectionDetector
from backend.security.input_validation import InputValidator
from backend.security.output_validation import OutputValidationResult, OutputValidator
from backend.security.pii_protection import PIIDetector, PIIFinding
from backend.security.secret_scanner import SecretFinding, SecretScanner
from backend.vector_store.base import VectorSearchResult


@dataclass(frozen=True)
class SecurityAuditResult:
    """Security audit record for a single pipeline query and output."""

    query_safe: bool
    input_injection_findings: list[InjectionFinding] = field(default_factory=list)
    document_injection_findings: list[InjectionFinding] = field(default_factory=list)
    secret_findings: list[SecretFinding] = field(default_factory=list)
    pii_findings: list[PIIFinding] = field(default_factory=list)
    output_validation: OutputValidationResult | None = None
    blocked_reason: str | None = None


class SecurityPolicy:
    """Configurable security policy enforcing trust boundaries and redaction."""

    def __init__(
        self,
        *,
        block_direct_injection: bool = True,
        redact_output_pii: bool = False,
        input_validator: InputValidator | None = None,
        output_validator: OutputValidator | None = None,
    ) -> None:
        self.block_direct_injection = block_direct_injection
        self.redact_output_pii = redact_output_pii
        self.input_validator = input_validator if input_validator is not None else InputValidator()
        self.output_validator = (
            output_validator if output_validator is not None else OutputValidator()
        )
        self.injection_detector = PromptInjectionDetector()
        self.secret_scanner = SecretScanner()
        self.pii_detector = PIIDetector()

    def check_input(self, query: str) -> tuple[str, list[InjectionFinding], str | None]:
        """Validate query and scan for direct prompt injection."""
        cleaned = self.input_validator.validate_query(query)
        findings = self.injection_detector.scan(cleaned)
        if self.block_direct_injection and findings:
            return (
                cleaned,
                findings,
                f"Blocked direct prompt injection ({findings[0].pattern_name}).",
            )
        return cleaned, findings, None

    def audit_output(
        self,
        answer: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
        input_injections: Sequence[InjectionFinding] = (),
        doc_injections: Sequence[InjectionFinding] = (),
    ) -> SecurityAuditResult:
        """Audit generated output for secrets, PII, and citation validity."""
        out_val = self.output_validator.validate(answer, retrieved_results=retrieved_results)
        pii_findings = self.pii_detector.detect(out_val.sanitized_output)
        final_text = (
            self.pii_detector.redact(out_val.sanitized_output)
            if (self.redact_output_pii and pii_findings)
            else out_val.sanitized_output
        )
        if final_text != out_val.sanitized_output:
            out_val = OutputValidationResult(
                is_safe=out_val.is_safe,
                sanitized_output=final_text,
                secret_findings=out_val.secret_findings,
                citation_report=out_val.citation_report,
                issues=out_val.issues,
            )

        return SecurityAuditResult(
            query_safe=len(input_injections) == 0,
            input_injection_findings=list(input_injections),
            document_injection_findings=list(doc_injections),
            secret_findings=out_val.secret_findings,
            pii_findings=pii_findings,
            output_validation=out_val,
        )
