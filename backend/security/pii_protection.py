"""Configurable pattern-based PII detection and redaction.

Limitation:
    Regex-based PII detection cannot guarantee 100% recall on unstructured names
    or obfuscated identifiers and may produce false positives on numeric IDs.
    Detections indicate pattern matches, not confirmed sensitive records.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email_pattern", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone_pattern", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("card_like_pattern", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
)


@dataclass(frozen=True)
class PIIFinding:
    """Pattern-matched PII candidate (does not store raw PII value)."""

    pii_type: str
    start: int
    end: int
    confirmed: bool = False


class PIIDetector:
    """Detects and optionally redacts common PII patterns without mutating source objects."""

    def detect(self, text: str) -> list[PIIFinding]:
        if not text:
            return []
        findings: list[PIIFinding] = []
        for ptype, pat in _PII_PATTERNS:
            for match in pat.finditer(text):
                findings.append(PIIFinding(pii_type=ptype, start=match.start(), end=match.end()))
        return findings

    def redact(self, text: str, replacement: str = "[REDACTED_PII]") -> str:
        if not text:
            return text
        out = text
        for _, pat in _PII_PATTERNS:
            out = pat.sub(replacement, out)
        return out


def redact_pii(text: str) -> str:
    """Return a redacted copy of `text` without modifying any original source."""
    return PIIDetector().redact(text)
