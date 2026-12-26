"""Citation parsing and formatting utilities."""

from __future__ import annotations

import re
from collections.abc import Sequence

from backend.grounding.models import (
    CitationReference,
    ClaimAttribution,
    ClaimSupportStatus,
)
from backend.vector_store.base import VectorSearchResult

_SOURCE_TAG_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
_CHUNK_TAG_RE = re.compile(r"\[(chk_[a-zA-Z0-9_-]+)\]")
_ANY_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")


class CitationParser:
    """Parses [Source N] and [chunk_id] citation tags from generated text."""

    def parse(self, text: str) -> list[CitationReference]:
        if not text:
            return []
        refs: list[CitationReference] = []
        for match in _ANY_BRACKET_RE.finditer(text):
            raw_tag = match.group(0)
            inner = match.group(1).strip()

            src_m = _SOURCE_TAG_RE.fullmatch(raw_tag)
            if src_m:
                rank_val = int(src_m.group(1))
                refs.append(CitationReference(raw_tag=raw_tag, source_rank=rank_val))
                continue

            chk_m = _CHUNK_TAG_RE.fullmatch(raw_tag)
            if chk_m:
                refs.append(CitationReference(raw_tag=raw_tag, chunk_id=chk_m.group(1)))
                continue

            if "source" in inner.lower() or inner.lower().startswith("chk"):
                refs.append(
                    CitationReference(
                        raw_tag=raw_tag,
                        is_valid=False,
                        error=f"Malformed citation tag: {raw_tag}",
                    )
                )
        return refs


class CitationFormatter:
    """Formats attributed claims and source provenance cleanly."""

    @staticmethod
    def build_reference_from_result(result: VectorSearchResult) -> CitationReference:
        meta = result.chunk.metadata
        return CitationReference(
            raw_tag=f"[Source {result.rank}]",
            source_rank=result.rank,
            chunk_id=result.chunk.chunk_id,
            doc_id=result.chunk.doc_id,
            filename=str(meta.get("filename", "unknown")),
            page_number=meta.get("page_number"),
            is_valid=True,
        )

    def format_grounded_summary(
        self,
        attributions: Sequence[ClaimAttribution],
    ) -> str:
        """Render claim attributions grouped with explicit support status labels."""
        if not attributions:
            return ""
        lines: list[str] = []
        for attr in attributions:
            status_label = attr.status.value.upper()
            if attr.status == ClaimSupportStatus.PARTIALLY_SUPPORTED:
                status_label = "PARTIAL_SUPPORT (not full proof)"
            cites = ", ".join(
                f"{c.raw_tag} ({c.filename}"
                + (f" p.{c.page_number}" if c.page_number is not None else "")
                + ")"
                for c in attr.citations
                if c.is_valid
            )
            cite_suffix = f" -> {cites}" if cites else " -> (no supporting citation)"
            lines.append(f"[{status_label}] {attr.claim.text}{cite_suffix}")
        return "\n".join(lines)
