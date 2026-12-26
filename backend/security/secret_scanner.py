"""Secret detection and redaction (never logs or prints raw credentials)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b", re.IGNORECASE)),
    (
        "generic_credential",
        re.compile(
            r"\b(?:api_key|apikey|password|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9._\-]{8,}['\"]?",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SecretFinding:
    """Detected secret category and span (never stores the raw secret value)."""

    secret_type: str
    start: int
    end: int


class SecretScanner:
    """Scans and redacts credential patterns from text."""

    def scan(self, text: str) -> list[SecretFinding]:
        if not text:
            return []
        findings: list[SecretFinding] = []
        for stype, pat in _SECRET_PATTERNS:
            for match in pat.finditer(text):
                findings.append(
                    SecretFinding(secret_type=stype, start=match.start(), end=match.end())
                )
        return findings

    def redact(self, text: str, replacement: str = "[REDACTED_SECRET]") -> str:
        if not text:
            return text
        redacted = text
        for _, pat in _SECRET_PATTERNS:
            redacted = pat.sub(replacement, redacted)
        return redacted


def redact_secrets(text: str) -> str:
    """Convenience helper to redact common secret patterns from `text`."""
    return SecretScanner().redact(text)
