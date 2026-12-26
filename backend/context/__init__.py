"""Phase 3 Context Engineering Engine: compression, MMR, redundancy, and token-budget packing."""

from backend.context.compressor import ContextualCompressor, sanitize_untrusted_text
from backend.context.mmr import mmr_select
from backend.context.models import ContextItemDecision, ContextPackage
from backend.context.packer import ContextPacker, estimate_tokens

__all__ = [
    "ContextItemDecision",
    "ContextPackage",
    "ContextPacker",
    "ContextualCompressor",
    "estimate_tokens",
    "mmr_select",
    "sanitize_untrusted_text",
]
