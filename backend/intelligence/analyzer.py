"""Rule-based explainable query analyzer for intent, complexity, and ambiguity."""

from __future__ import annotations

import re

from backend.chunking.normalizer import normalize_text
from backend.intelligence.models import QueryAnalysis, QueryComplexity, QueryIntent

_WORD_RE = re.compile(r"[A-Za-z0-9_'-]+")
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9_-]{1,}|[A-Z]{2,}[0-9]*)\b")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_AMBIGUOUS_PRONOUNS = frozenset(
    {"it", "they", "them", "this", "that", "those", "these", "he", "she"}
)
_COMPARISON_MARKERS = (
    "compare",
    "comparison",
    "difference",
    "differ",
    "versus",
    " vs ",
    "better than",
)
_PROCEDURAL_MARKERS = ("how to", "how do", "steps to", "configure", "implement", "install", "setup")
_MULTI_HOP_MARKERS = (" and then ", " after ", " based on ", " which of ", " both ", " also ")
_EXPLORATORY_MARKERS = (
    "explain",
    "overview",
    "summarize",
    "describe",
    "why ",
    "trade-off",
    "tradeoff",
)


class QueryAnalyzer:
    """Deterministic, explainable query analyzer."""

    def analyze(self, query: str) -> QueryAnalysis:
        """Analyze a user query for intent, complexity, keywords, entities, and ambiguity."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        normalized = normalize_text(query, preserve_newlines=False)
        lowered = normalized.lower()
        tokens = _WORD_RE.findall(lowered)
        token_count = len(tokens)

        keywords: list[str] = []
        seen_kw: set[str] = set()
        for tok in tokens:
            if tok not in _STOPWORDS and len(tok) > 1 and tok not in seen_kw:
                seen_kw.add(tok)
                keywords.append(tok)

        entities: list[str] = []
        seen_ent: set[str] = set()
        for idx, match in enumerate(_ENTITY_RE.finditer(normalized)):
            ent = match.group(0)
            # Skip sentence-initial common question words
            if idx == 0 and ent.lower() in _STOPWORDS:
                continue
            if ent not in seen_ent:
                seen_ent.add(ent)
                entities.append(ent)

        info_density = len(keywords) / token_count if token_count > 0 else 0.0

        ambiguity_reasons: list[str] = []
        if token_count <= 2:
            ambiguity_reasons.append("very_short_query")
        if any(p in tokens for p in _AMBIGUOUS_PRONOUNS) and not entities:
            ambiguity_reasons.append("unresolved_pronoun_reference")
        if len(keywords) == 0:
            ambiguity_reasons.append("no_content_keywords")
        is_ambiguous = len(ambiguity_reasons) > 0

        # Intent classification
        intent, confidence, rationale = self._classify_intent(
            lowered=lowered,
            tokens=tokens,
            entities=entities,
        )

        # Complexity estimation
        clause_markers = sum(
            1 for m in (" and ", " or ", ";", "?", " versus ", " vs ") if m in f" {lowered} "
        )
        if intent == QueryIntent.MULTI_HOP or (token_count >= 14 and clause_markers >= 2):
            complexity = QueryComplexity.COMPLEX
        elif intent in {QueryIntent.COMPARISON, QueryIntent.PROCEDURAL} or token_count >= 8:
            complexity = QueryComplexity.MODERATE
        else:
            complexity = QueryComplexity.SIMPLE

        return QueryAnalysis(
            original_query=query,
            normalized_query=normalized,
            intent=intent,
            complexity=complexity,
            keywords=keywords,
            entities=entities,
            token_count=token_count,
            information_density=info_density,
            is_ambiguous=is_ambiguous,
            ambiguity_reasons=ambiguity_reasons,
            rationale=rationale,
            confidence_heuristic=confidence,
        )

    @staticmethod
    def _classify_intent(
        *,
        lowered: str,
        tokens: list[str],
        entities: list[str],
    ) -> tuple[QueryIntent, float, str]:
        padded = f" {lowered} "
        if any(m in padded for m in _COMPARISON_MARKERS):
            return (
                QueryIntent.COMPARISON,
                0.85,
                "Detected explicit comparison marker (compare/vs/difference).",
            )
        if (
            any(m in padded for m in _MULTI_HOP_MARKERS)
            or (lowered.count("?") >= 2)
            or (len(entities) >= 2 and " and " in padded)
        ):
            return (
                QueryIntent.MULTI_HOP,
                0.80,
                "Detected multi-clause or multi-entity chaining requiring multi-hop evidence.",
            )
        if any(lowered.startswith(m) or m in padded for m in _PROCEDURAL_MARKERS):
            return (
                QueryIntent.PROCEDURAL,
                0.82,
                "Detected procedural/instructional query phrasing.",
            )
        if any(m in padded for m in _EXPLORATORY_MARKERS):
            return (
                QueryIntent.EXPLORATORY,
                0.76,
                "Detected broad explanatory or summarization request.",
            )
        if any(t in {"what", "when", "where", "who", "which", "define"} for t in tokens[:3]):
            return (
                QueryIntent.FACTUAL,
                0.78,
                "Detected direct factual/definitional interrogative.",
            )
        return (
            QueryIntent.SEMANTIC,
            0.70,
            "Defaulted to semantic retrieval for general conceptual query.",
        )
