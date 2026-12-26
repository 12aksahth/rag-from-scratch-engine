"""Custom NumPy vector mathematics and initial Phase 1 vector storage."""

from backend.vector_store.base import VectorRecord, VectorSearchResult, VectorStore
from backend.vector_store.in_memory import InMemoryVectorStore
from backend.vector_store.math import (
    VectorMathError,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    normalize_vector,
    top_k_search,
    vector_norm,
)

__all__ = [
    "InMemoryVectorStore",
    "VectorMathError",
    "VectorRecord",
    "VectorSearchResult",
    "VectorStore",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
    "normalize_vector",
    "top_k_search",
    "vector_norm",
]
