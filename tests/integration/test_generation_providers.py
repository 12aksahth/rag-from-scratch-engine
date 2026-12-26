"""Integration tests for OpenAICompatibleGenerator retry, error normalization, and fallback."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

from backend.generation import (
    DeterministicLocalGenerator,
    FallbackGenerator,
    OpenAICompatibleGenerator,
    ProviderAuthenticationError,
    ProviderTimeoutError,
    RetryPolicy,
)


def test_openai_compatible_retry_and_error_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    # 1. 401 Authentication error -> not retried, raises ProviderAuthenticationError
    resp_401 = httpx.Response(401, request=req)
    client_401 = MagicMock()
    client_401.__enter__.return_value = client_401
    client_401.post.side_effect = httpx.HTTPStatusError("unauth", request=req, response=resp_401)
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client_401))

    gen = OpenAICompatibleGenerator(
        api_key="test-key-not-real",
        retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.0, max_delay_seconds=0.0),
    )
    with pytest.raises(ProviderAuthenticationError):
        gen.generate("What is RAG?", "[Source 1] RAG.")
    assert client_401.post.call_count == 1

    # 2. 429 Rate limit -> retried then succeeds
    resp_429 = httpx.Response(429, request=req)
    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "id": "req_123",
        "choices": [{"message": {"content": "Answer [Source 1]."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    client_retry = MagicMock()
    client_retry.__enter__.return_value = client_retry
    client_retry.post.side_effect = [
        httpx.HTTPStatusError("rate limit", request=req, response=resp_429),
        ok_resp,
    ]
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client_retry))

    res = gen.generate("What is RAG?", "[Source 1] RAG.")
    assert res.answer == "Answer [Source 1]."
    assert res.metadata["retry_count"] == 1
    assert res.metadata["request_id"] == "req_123"
    assert res.metadata["finish_reason"] == "stop"

    # 3. Timeout exhaustion -> ProviderTimeoutError -> FallbackGenerator catches and falls back
    client_to = MagicMock()
    client_to.__enter__.return_value = client_to
    client_to.post.side_effect = httpx.ReadTimeout("timeout", request=req)
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client_to))

    with pytest.raises(ProviderTimeoutError):
        gen.generate("What is RAG?", "[Source 1] RAG.")

    fb = FallbackGenerator([gen, DeterministicLocalGenerator()])
    fb_res = fb.generate("What is RAG?", "[Source 1] RAG.")
    assert "[local-mock]" in fb_res.answer
    assert fb_res.metadata["fallback_used"] is True

    # 4. 403 Forbidden -> not retried, secret not leaked in error message
    resp_403 = httpx.Response(403, request=req)
    client_403 = MagicMock()
    client_403.__enter__.return_value = client_403
    client_403.post.side_effect = httpx.HTTPStatusError(
        "forbidden sk-secret-value-do-not-leak", request=req, response=resp_403
    )
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client_403))

    with pytest.raises(ProviderAuthenticationError) as exc_info:
        gen.generate("What is RAG?", "[Source 1] RAG.")
    assert client_403.post.call_count == 1
    assert "test-key-not-real" not in str(exc_info.value)
