"""Deterministic query decomposition with dependency tracking and cycle detection."""

from __future__ import annotations

import re

from backend.chunking.normalizer import normalize_text
from backend.intelligence.models import DecompositionResult, SubQuestion

_SPLIT_CONJUNCTION_RE = re.compile(
    r"\s+(?:and then|and also|as well as|and|vs\.?|versus)\s+",
    re.IGNORECASE,
)
_COMPARE_PREFIX_RE = re.compile(
    r"^(?:compare|what is the difference between|contrast)\s+(.+)$",
    re.IGNORECASE,
)


class QueryDecomposer:
    """Breaks compound or multi-hop questions into bounded, cycle-free subquestions."""

    def __init__(self, *, max_subquestions: int = 4) -> None:
        if max_subquestions <= 0:
            raise ValueError("max_subquestions must be a positive integer.")
        self.max_subquestions = max_subquestions

    def decompose(self, query: str) -> DecompositionResult:
        """Decompose `query` into ordered SubQuestions with dependency tracking."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        cleaned = normalize_text(query, preserve_newlines=False)
        raw_parts: list[str] = []

        # 1. Multiple explicit question marks
        if cleaned.count("?") >= 2:
            raw_parts = [p.strip() + "?" for p in cleaned.split("?") if p.strip()]
        else:
            # 2. Comparison prefix ("Compare A and B")
            cmp_match = _COMPARE_PREFIX_RE.match(cleaned.rstrip("?"))
            if cmp_match:
                body = cmp_match.group(1)
                parts = [p.strip() for p in _SPLIT_CONJUNCTION_RE.split(body) if p.strip()]
                if len(parts) >= 2:
                    raw_parts = [f"What are the key properties of {p}?" for p in parts]
            # 3. General compound conjunction split
            if not raw_parts:
                parts = [p.strip() for p in _SPLIT_CONJUNCTION_RE.split(cleaned) if p.strip()]
                if len(parts) >= 2 and all(len(p.split()) >= 2 for p in parts):
                    raw_parts = parts

        if len(raw_parts) <= 1:
            return DecompositionResult(
                original_query=query,
                is_decomposed=False,
                subquestions=[SubQuestion(sub_id="sub_1", text=cleaned, depends_on=(), order=0)],
                cycle_detected=False,
                reason="Query is atomic; no decomposition required.",
            )

        # Deduplicate while preserving order and bounding count
        subquestions: list[SubQuestion] = []
        seen: set[str] = set()
        sequential_chain = " and then " in cleaned.lower() or " after " in cleaned.lower()

        for part in raw_parts:
            norm_part = part.strip()
            key = norm_part.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            idx = len(subquestions)
            sub_id = f"sub_{idx + 1}"
            deps = (f"sub_{idx}",) if (sequential_chain and idx > 0) else ()
            subquestions.append(
                SubQuestion(
                    sub_id=sub_id,
                    text=norm_part,
                    depends_on=deps,
                    order=idx,
                )
            )
            if len(subquestions) >= self.max_subquestions:
                break

        cycle_detected = self._has_cycle(subquestions)
        return DecompositionResult(
            original_query=query,
            is_decomposed=len(subquestions) > 1,
            subquestions=subquestions,
            cycle_detected=cycle_detected,
            reason=f"Decomposed into {len(subquestions)} bounded subquestions.",
        )

    @staticmethod
    def _has_cycle(subquestions: list[SubQuestion]) -> bool:
        adj = {sq.sub_id: set(sq.depends_on) for sq in subquestions}
        visiting: set[str] = set()
        visited: set[str] = set()

        def _dfs(node: str) -> bool:
            if node in visiting:
                return True
            if node in visited:
                return False
            visiting.add(node)
            for dep in adj.get(node, ()):
                if _dfs(dep):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        return any(_dfs(sq.sub_id) for sq in subquestions)
