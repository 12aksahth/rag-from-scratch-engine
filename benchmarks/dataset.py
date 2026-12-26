"""Deterministic synthetic & domain-grounded benchmark dataset (separate from unit fixtures)."""

from __future__ import annotations

from dataclasses import dataclass

from backend.chunking.models import Chunk
from backend.evaluation.metrics import QueryJudgment

_TOPICS: list[tuple[str, str, str]] = [
    (
        "bm25",
        "Okapi BM25 sparse lexical retrieval ranks documents using term frequency, inverse document frequency, and document length normalization parameters k1 and b.",
        "How does BM25 use term frequency and document length normalization?",
    ),
    (
        "rrf",
        "Reciprocal Rank Fusion combines multiple ranked lists using 1 / (k + rank) without requiring score calibration across incompatible scales.",
        "How does Reciprocal Rank Fusion combine multiple ranked lists?",
    ),
    (
        "lsh",
        "Random hyperplane Locality-Sensitive Hashing projects vectors onto Gaussian hyperplanes to group similar cosine directions into hash buckets.",
        "How does random hyperplane LSH group similar vectors into buckets?",
    ),
    (
        "persistence",
        "PersistentVectorStore writes a versioned JSON manifest and NumPy .npy matrix atomically using temporary files and SHA-256 checksums.",
        "How does PersistentVectorStore ensure atomic writes and data integrity?",
    ),
    (
        "filtering",
        "Metadata filtering evaluates equality, range, inclusion, and nested logical AND/OR predicates safely without calling eval().",
        "How does metadata filtering evaluate nested predicates safely?",
    ),
    (
        "reranking",
        "Rerankers refine top-N candidate passages using score baselines, weighted lexical overlap, or optional neural cross-encoder models.",
        "How do rerankers refine candidate passages?",
    ),
    (
        "evaluation",
        "Retrieval evaluation measures Precision@K, Recall@K, MRR, DCG@K, nDCG@K, Hit Rate@K, and Mean Average Precision against relevance judgments.",
        "Which metrics are used to evaluate retrieval quality?",
    ),
    (
        "cosine",
        "Cosine similarity divides the dot product by the product of L2 norms and returns 0.0 safely when either vector is a zero vector.",
        "How does cosine similarity handle zero vectors?",
    ),
]


@dataclass(frozen=True)
class BenchmarkDataset:
    """Container for benchmark chunks and relevance judgments."""

    name: str
    chunks: list[Chunk]
    judgments: list[QueryJudgment]


def build_benchmark_dataset(*, num_distractors: int = 120) -> BenchmarkDataset:
    """Build a deterministic benchmark dataset with 16 core chunks + synthetic distractors."""
    chunks: list[Chunk] = []
    judgments: list[QueryJudgment] = []

    for idx, (topic, body, query) in enumerate(_TOPICS):
        primary_id = f"bench_{topic}_0"
        secondary_id = f"bench_{topic}_1"
        chunks.append(
            Chunk(
                text=body,
                chunk_id=primary_id,
                doc_id=f"doc_{topic}",
                chunk_index=0,
                start_char=0,
                end_char=len(body),
                metadata={"category": topic, "file_type": "md", "page_number": idx + 1},
            )
        )
        sec_text = f"Supplementary note on {topic}: {body}"
        chunks.append(
            Chunk(
                text=sec_text,
                chunk_id=secondary_id,
                doc_id=f"doc_{topic}",
                chunk_index=1,
                start_char=0,
                end_char=len(sec_text),
                metadata={"category": topic, "file_type": "txt", "page_number": idx + 1},
            )
        )
        judgments.append(
            QueryJudgment(
                query_id=f"q_{topic}",
                query=query,
                relevant_ids=frozenset({primary_id, secondary_id}),
                relevance_grades={primary_id: 2.0, secondary_id: 1.0},
            )
        )

    for d in range(num_distractors):
        text = (
            f"Distractor record {d}: general software engineering note on logging, "
            f"telemetry, configuration parsing, and container orchestration batch {d % 10}."
        )
        chunks.append(
            Chunk(
                text=text,
                chunk_id=f"bench_dist_{d}",
                doc_id=f"doc_dist_{d}",
                chunk_index=0,
                start_char=0,
                end_char=len(text),
                metadata={"category": "distractor", "file_type": "txt", "page_number": (d % 5) + 1},
            )
        )

    return BenchmarkDataset(
        name=f"phase2-synthetic-{len(chunks)}chunks",
        chunks=chunks,
        judgments=judgments,
    )
