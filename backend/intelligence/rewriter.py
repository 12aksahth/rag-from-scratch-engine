"""Deterministic query rewriter preserving user intent and traceability."""

from __future__ import annotations

import re

from backend.chunking.normalizer import normalize_text
from backend.intelligence.analyzer import QueryAnalyzer
from backend.intelligence.models import QueryRewriteResult

_LEADING_FILLER_RE = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|tell me\s+|explain to me\s+)+",
    re.IGNORECASE,
)


class QueryRewriter:
    """Normalizes queries and generates safe alternative retrieval formulations."""

    def __init__(self, *, max_rewrites: int = 3) -> None:
        if max_rewrites <= 0:
            raise ValueError("max_rewrites must be a positive integer.")
        self.max_rewrites = max_rewrites
        self._analyzer = QueryAnalyzer()

    def rewrite(self, query: str) -> QueryRewriteResult:
        """Normalize `query` and produce up to `max_rewrites` safe formulations."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        normalized = normalize_text(query, preserve_newlines=False)
        analysis = self._analyzer.analyze(normalized)
        applied_rules: list[str] = ["unicode_and_whitespace_normalization"]

        candidates: list[str] = [normalized]

        # Rule 1: Strip conversational filler prefixes
        stripped = _LEADING_FILLER_RE.sub("", normalized).strip()
        if stripped and stripped.lower() != normalized.lower():
            candidates.append(stripped)
            applied_rules.append("strip_conversational_filler")

        # Rule 2: Keyword-focused sparse-friendly formulation
        if analysis.keywords:
            kw_query = " ".join(analysis.keywords)
            if kw_query.lower() not in {c.lower() for c in candidates}:
                candidates.append(kw_query)
                applied_rules.append("keyword_distillation")

        # Rule 3: Entity + core keyword formulation when entities exist
        if analysis.entities and len(analysis.keywords) >= 2:
            ent_kw = " ".join(dict.fromkeys([*analysis.entities, *analysis.keywords[:4]]))
            if ent_kw.lower() not in {c.lower() for c in candidates}:
                candidates.append(ent_kw)
                applied_rules.append("entity_keyword_focus")

        deduped: list[str] = []
        seen: set[str] = set()
        for cand in candidates:
            key = cand.strip().lower()
            if key and key not in seen:
                seen.add(key)
                deduped.append(cand.strip())
            if len(deduped) >= self.max_rewrites:
                break

        return QueryRewriteResult(
            original_query=query,
            normalized_query=normalized,
            rewrites=deduped,
            applied_rules=applied_rules,
        )
