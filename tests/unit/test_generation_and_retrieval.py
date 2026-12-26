"""Unit tests for DenseRetriever and generation adapters."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

from backend.chunking.models import Chunk
from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.generation import (
    DeterministicDevGenerator,
    GenerationError,
    OpenAICompatibleGenerator,
)
from backend.retrieval import DenseRetriever, format_grounded_context
from backend.vector_store import InMemoryVectorStore


def test_deterministic_dev_generator_with_and_without_context() -> None:
    gen = DeterministicDevGenerator()
    assert gen.is_live_llm is False

    empty_res = gen.generate("What is RAG?", "")
    assert empty_res.is_live_llm is False
    assert empty_res.notice is not None
    assert "No relevant context" in empty_res.answer

    embedder = DeterministicTestEmbedder(dimension=32)
    store = InMemoryVectorStore()
    chunk = Chunk(
        text="RAG grounds LLM answers in retrieved documents.",
        chunk_id="chk_rag",
        doc_id="doc_rag",
        chunk_index=0,
        start_char=0,
        end_char=48,
        metadata={"filename": "rag.md", "page_number": 1},
    )
    store.add([chunk], embedder.embed_batch([chunk.text]))

    retriever = DenseRetriever(embedder=embedder, vector_store=store, default_top_k=1)
    results = retriever.retrieve("How does RAG ground answers?")
    ctx = format_grounded_context(results)
    assert "rag.md, page 1" in ctx

    res = gen.generate("How does RAG ground answers?", ctx, retrieved_results=results)
    assert res.is_live_llm is False
    assert "rag.md p.1" in res.answer
    assert "chk_rag" in res.answer


def test_openai_compatible_generator_validation_and_mocked_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(GenerationError):
        OpenAICompatibleGenerator(api_key="")

    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Grounded answer [Source 1]."}}],
        "usage": {"total_tokens": 42},
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = mock_response
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=mock_client))

    gen = OpenAICompatibleGenerator(api_key="test-key-not-real", model="gpt-4o-mini")
    assert gen.is_live_llm is True
    result = gen.generate("What is RAG?", "[Source 1] RAG uses retrieval.")
    assert result.answer == "Grounded answer [Source 1]."
    assert result.is_live_llm is True
    assert result.metadata["usage"] == {"total_tokens": 42}

    # Malformed JSON response
    mock_response.json.side_effect = ValueError("invalid json")
    with pytest.raises(GenerationError):
        gen.generate("What is RAG?", "[Source 1] RAG uses retrieval.")

    # Missing choices key
    mock_response.json.side_effect = None
    mock_response.json.return_value = {"unexpected": []}
    with pytest.raises(GenerationError):
        gen.generate("What is RAG?", "[Source 1] RAG uses retrieval.")

    # HTTP error path
    mock_client.post.side_effect = httpx.ConnectError("connection refused")
    with pytest.raises(GenerationError):
        gen.generate("What is RAG?", "[Source 1] RAG uses retrieval.")
