"""Deterministic and extensible factual claim extraction."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from backend.grounding.models import FactualClaim

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_TAG_RE = re.compile(r"\[(?:Source\s+\d+|chk_[a-f0-9]+)\]", re.IGNORECASE)


class ClaimExtractor(ABC):
    """Abstract interface for extracting factual claims from generated text."""

    @abstractmethod
    def extract(self, answer: str) -> list[FactualClaim]:
        """Extract ordered FactualClaim objects from `answer`."""


class DeterministicClaimExtractor(ClaimExtractor):
    """Sentence-level deterministic claim extractor."""

    def extract(self, answer: str) -> list[FactualClaim]:
        if not answer or not answer.strip():
            return []

        raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
        claims: list[FactualClaim] = []
        for idx, sent in enumerate(raw_sentences):
            # Skip pure boilerplate/notice lines
            if sent.lower().startswith(("note:", "[deterministic-dev-adapter]", "abstaining:")):
                continue
            cleaned = _CITATION_TAG_RE.sub("", sent).strip(" -•")
            if len(cleaned.split()) < 3:
                continue
            claims.append(
                FactualClaim(
                    claim_id=f"claim_{len(claims) + 1}",
                    text=sent,
                    sentence_index=idx,
                )
            )
        return claims
