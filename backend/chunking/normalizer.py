"""Text normalization and whitespace cleanup utilities."""

from __future__ import annotations

import re
import unicodedata

_INLINE_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ALL_WS_RE = re.compile(r"\s+")


def normalize_text(
    text: str,
    *,
    lowercase: bool = False,
    preserve_newlines: bool = True,
) -> str:
    """Normalize Unicode, line endings, and excessive whitespace.

    Args:
        text: Input string to normalize.
        lowercase: Whether to lowercase the normalized text.
        preserve_newlines: If True, collapses runs of 3+ newlines to 2 newlines
            while collapsing horizontal whitespace to single spaces. If False,
            collapses all whitespace runs to single spaces.

    Returns:
        Cleaned, stripped string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str for text normalization, got {type(text).__name__}.")

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control characters except newline/tab
    cleaned = "".join(
        ch for ch in cleaned if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )

    if preserve_newlines:
        lines = [_INLINE_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    else:
        cleaned = _ALL_WS_RE.sub(" ", cleaned).strip()

    if lowercase:
        cleaned = cleaned.lower()

    return cleaned
