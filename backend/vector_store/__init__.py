"""Custom NumPy vector mathematics, ANN indexing, and Phase 1/2 vector storage."""

from backend.vector_store.ann import ANNComparisonResult, LSHIndex
from backend.vector_store.base import VectorRecord, VectorSearchResult, VectorStore
from backend.vector_store.in_memory import InMemoryVectorStore
from backend.vector_store.math import (
    VectorMathError,
    batch_top_k_search,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    normalize_vector,
    top_k_search,
    vector_norm,
)
from backend.vector_store.persistent import CorruptedIndexError, PersistentVectorStore

__all__ = [
    "ANNComparisonResult",
    "CorruptedIndexError",
    "InMemoryVectorStore",
    "LSHIndex",
    "PersistentVectorStore",
    "VectorMathError",
    "VectorRecord",
    "VectorSearchResult",
    "VectorStore",
    "batch_top_k_search",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
    "normalize_vector",
    "top_k_search",
    "vector_norm",
]
