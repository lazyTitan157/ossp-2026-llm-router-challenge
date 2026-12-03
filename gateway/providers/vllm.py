# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Adapter for a vLLM server exposing the OpenAI-compatible API.

vLLM already speaks the OpenAI wire format, so this adapter is thin: it forwards
the payload, maps transport failures onto the provider-neutral error taxonomy,
and extracts the fields the control plane needs.  Any other OpenAI-compatible
backend (Ollama, LocalAI, a hosted OpenAI endpoint) works through this same
adapter by pointing ``base_url`` elsewhere.
"""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, Optional

import httpx

from .base import ChatResult, Provider, ProviderHealth
from .errors import ProviderError, ProviderStatus


class VLLMProvider(Provider):
    name = "vllm"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: Optional[str] = None,
        request_timeout: float = 60.0,
        connect_timeout: float = 5.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        timeout = httpx.Timeout(request_timeout, connect=connect_timeout)
        self._client = httpx.AsyncClient(
            base_url=self._base_url, headers=headers, timeout=timeout
        )

    async def chat(self, payload: Dict[str, Any]) -> ChatResult:
        body = dict(payload)
        body["stream"] = False
        started = time.monotonic()
        try:
            response = await self._client.post("/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                ProviderStatus.TIMEOUT,
                f"요청이 제한 시간을 초과했습니다: {exc}",
                provider=self.name,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                ProviderStatus.UNAVAILABLE,
                f"vLLM 서버에 연결할 수 없습니다: {exc}",
                provider=self.name,
            ) from exc

        latency_ms = (time.monotonic() - started) * 1000.0
        self._raise_for_status(response)

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                ProviderStatus.UPSTREAM_ERROR,
                f"vLLM 응답을 JSON으로 해석할 수 없습니다: {exc}",
                provider=self.name,
                http_status=response.status_code,
            ) from exc

        usage = data.get("usage") or {}
        return ChatResult(
            provider=self.name,
            model=data.get("model", body.get("model", "")),
            raw=data,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=latency_ms,
        )

    async def stream(self, payload: Dict[str, Any]) -> AsyncIterator[bytes]:
        body = dict(payload)
        body["stream"] = True
        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=body
            ) as response:
                if response.status_code >= 400:
                    # Drain the body so the error carries the provider's detail.
                    detail = (await response.aread()).decode("utf-8", "replace")
                    self._raise_for_status(response, detail)
                async for chunk in response.aiter_raw():
                    if chunk:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(
                ProviderStatus.TIMEOUT,
                f"스트리밍이 제한 시간을 초과했습니다: {exc}",
                provider=self.name,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                ProviderStatus.UNAVAILABLE,
                f"vLLM 스트리밍 연결에 실패했습니다: {exc}",
                provider=self.name,
            ) from exc

    async def health(self) -> ProviderHealth:
        started = time.monotonic()
        try:
            response = await self._client.get("/models")
        except httpx.HTTPError as exc:
            return ProviderHealth(
                name=self.name,
                healthy=False,
                detail=str(exc),
                checked_at=time.time(),
            )
        latency_ms = (time.monotonic() - started) * 1000.0
        return ProviderHealth(
            name=self.name,
            healthy=response.status_code < 500,
            detail=f"HTTP {response.status_code}",
            latency_ms=latency_ms,
            checked_at=time.time(),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _raise_for_status(
        self, response: httpx.Response, detail: Optional[str] = None
    ) -> None:
        if response.status_code < 400:
            return
        message = detail if detail is not None else response.text
        status = _STATUS_MAP.get(response.status_code)
        if status is None:
            status = (
                ProviderStatus.UPSTREAM_ERROR
                if response.status_code >= 500
                else ProviderStatus.BAD_REQUEST
            )
        raise ProviderError(
            status,
            f"vLLM HTTP {response.status_code}: {message[:500]}",
            provider=self.name,
            http_status=response.status_code,
        )


_STATUS_MAP = {
    400: ProviderStatus.BAD_REQUEST,
    401: ProviderStatus.UNAUTHORIZED,
    403: ProviderStatus.UNAUTHORIZED,
    404: ProviderStatus.BAD_REQUEST,
    422: ProviderStatus.BAD_REQUEST,
    429: ProviderStatus.RATE_LIMITED,
}
