# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""The OpenAI-compatible ``/v1/chat/completions`` endpoint.

In this milestone the request is validated, forwarded to the primary provider
and returned.  The governance pipeline (session aggregation, budget caps, loop
detection, PII masking) is inserted ahead of the provider call in later
milestones; the handler shape stays the same so those layers slot in without
touching the wire contract.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from ..providers import ProviderRegistry
from ..providers.errors import ProviderError
from ..schemas import ChatCompletionRequest
from .deps import get_registry
from .errors import provider_error_response

router = APIRouter()


@router.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    registry: ProviderRegistry = Depends(get_registry),
):
    provider = registry.primary
    payload = request.forward_payload()

    if request.stream:
        return StreamingResponse(
            _stream_body(provider, payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    result = await provider.chat(payload)
    return JSONResponse(content=result.raw)


async def _stream_body(provider, payload):
    """Forward provider SSE chunks, converting a mid-stream failure to an
    OpenAI-style error event rather than a silent truncation."""

    try:
        async for chunk in provider.stream(payload):
            yield chunk
    except ProviderError as exc:
        response = provider_error_response(exc)
        yield b"data: " + response.body + b"\n\n"
        yield b"data: [DONE]\n\n"
