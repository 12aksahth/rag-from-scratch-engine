"""Hypothetical Document Embeddings (HyDE) interfaces and deterministic adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod

from backend.generation.base import LLMGenerator
from backend.intelligence.analyzer import QueryAnalyzer
from backend.intelligence.models import HyDEResult


class HyDEGenerator(ABC):
    """Abstract interface for generating hypothetical documents for retrieval."""

    @abstractmethod
    def generate_hypothetical(self, query: str) -> HyDEResult:
        """Generate a hypothetical passage for `query`. Never citable as evidence."""


class DeterministicHyDEGenerator(HyDEGenerator):
    """Offline deterministic HyDE generator for testing and unconfigured setups."""

    def __init__(self) -> None:
        self._analyzer = QueryAnalyzer()

    def generate_hypothetical(self, query: str) -> HyDEResult:
        analysis = self._analyzer.analyze(query)
        terms = ", ".join(analysis.keywords) if analysis.keywords else analysis.normalized_query
        hypothetical = (
            f"Technical overview addressing {analysis.normalized_query}. "
            f"Key concepts include {terms}."
        )
        return HyDEResult(
            original_query=query,
            hypothetical_text=hypothetical,
            generator_name="deterministic-hyde-adapter",
            is_hypothetical=True,
            is_citable_evidence=False,
        )


class LLMHyDEGenerator(HyDEGenerator):
    """HyDE generator backed by a configured LLMGenerator."""

    def __init__(self, generator: LLMGenerator) -> None:
        self.generator = generator

    def generate_hypothetical(self, query: str) -> HyDEResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        prompt_context = (
            "Write a concise, neutral technical passage that would plausibly answer "
            "the question below. This passage is only for dense vector retrieval."
        )
        res = self.generator.generate(query, prompt_context)
        return HyDEResult(
            original_query=query,
            hypothetical_text=res.answer,
            generator_name=f"llm-hyde:{res.provider}:{res.model}",
            is_hypothetical=True,
            is_citable_evidence=False,
        )
