"""Example end-to-end Phase 1 RAG workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.pipeline import RAGPipeline  # noqa: E402
from backend.chunking.chunkers import RecursiveCharacterChunker  # noqa: E402
from backend.embeddings.deterministic import DeterministicTestEmbedder  # noqa: E402
from backend.embeddings.sentence_transformers import SentenceTransformerEmbedder  # noqa: E402
from backend.generation.deterministic import DeterministicDevGenerator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 1 RAG example workflow.")
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Use SentenceTransformerEmbedder (downloads/loads all-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--query",
        default="How does cosine similarity relate to dot product and zero vectors?",
        help="Question to ask the RAG pipeline.",
    )
    args = parser.parse_args()

    embedder = (
        SentenceTransformerEmbedder("all-MiniLM-L6-v2")
        if args.semantic
        else DeterministicTestEmbedder(dimension=64)
    )
    pipeline = RAGPipeline(
        chunker=RecursiveCharacterChunker(chunk_size=300, chunk_overlap=40),
        embedder=embedder,
        generator=DeterministicDevGenerator(),
        default_top_k=3,
        default_metric="cosine",
    )

    sample_dir = PROJECT_ROOT / "examples" / "sample_docs"
    chunks = pipeline.ingest_directory(sample_dir)

    print(f"Indexed {len(chunks)} chunks from {sample_dir}")
    print(f"Embedder: {embedder.model_name} (semantic={embedder.is_semantic})")
    print("-" * 72)

    response = pipeline.query(args.query)
    print(f"Query: {response.query}\n")
    print("Answer:")
    print(response.answer)
    print("-" * 72)
    print("Sources:")
    for src in response.sources:
        page_info = f", page {src.page_number}" if src.page_number is not None else ""
        print(
            f"  [{src.rank}] {src.filename}{page_info} | chunk={src.chunk_id} | "
            f"{src.metric}={src.score:.4f}"
        )


if __name__ == "__main__":
    main()
