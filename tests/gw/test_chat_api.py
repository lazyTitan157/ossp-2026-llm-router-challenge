# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""API surface tests with a stub provider in place of a live backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

import pytest
from starlette.testclient import TestClient

from gateway.app import create_app
from gateway.providers import ChatResult, Provider, ProviderHealth, ProviderRegistry
from gateway.providers.errors import ProviderError, ProviderStatus


class StubProvider(Provider):
    name = "stub"

    def __init__(self, *, fail: Optional[ProviderStatus] = None) -> None:
        self._fail = fail
        self.received: Optional[Dict[str, Any]] = None

    async def chat(self, payload: Dict[str, Any]) -> ChatResult:
        self.received = payload
        if self._fail is not None:
            raise ProviderError(self._fail, "boom", provider=self.name)
        return ChatResult(
            provider=self.name,
            model=payload.get("model", "stub-model"),
            raw={
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "model": payload.get("model", "stub-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "total_tokens": 7,
                },
            },
            prompt_tokens=5,
            completion_tokens=2,
        )

    async def stream(self, payload: Dict[str, Any]) -> AsyncIterator[bytes]:
        if self._fail is not None:
            raise ProviderError(self._fail, "boom", provider=self.name)
        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def health(self) -> ProviderHealth:
        return ProviderHealth(name=self.name, healthy=self._fail is None)


def _client(provider: StubProvider) -> TestClient:
    app = create_app()

    @asynccontextmanager
    async def _lifespan(app):  # replace the real vLLM wiring
        app.state.registry = ProviderRegistry(provider)
        yield

    app.router.lifespan_context = _lifespan
    return TestClient(app)


def test_chat_completion_forwards_and_returns_openai_shape():
    provider = StubProvider()
    with _client(provider) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.3,
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hi"
    assert provider.received["temperature"] == 0.3


def test_models_endpoint_lists_served_model():
    with _client(StubProvider()) as client:
        resp = client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert len(body["data"]) >= 1


def test_provider_unavailable_maps_to_503():
    with _client(StubProvider(fail=ProviderStatus.UNAVAILABLE)) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        )
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "upstream_error"


def test_rate_limited_maps_to_429():
    with _client(StubProvider(fail=ProviderStatus.RATE_LIMITED)) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        )
    assert resp.status_code == 429


def test_streaming_passes_through_sse_chunks():
    with _client(StubProvider()) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            text = "".join(resp.iter_text())
    assert "[DONE]" in text
    assert "delta" in text


def test_healthz():
    with _client(StubProvider()) as client:
        assert client.get("/healthz").json()["status"] == "ok"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
