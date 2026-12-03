# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Map provider-neutral errors onto OpenAI-compatible HTTP error responses."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from ..providers.errors import ProviderError, ProviderStatus
from ..schemas import ErrorDetail, ErrorResponse

# How each normalised provider status surfaces to an OpenAI-compatible client.
_HTTP_STATUS = {
    ProviderStatus.BAD_REQUEST: 400,
    ProviderStatus.UNAUTHORIZED: 502,  # our creds, not the client's: upstream
    ProviderStatus.RATE_LIMITED: 429,
    ProviderStatus.UPSTREAM_ERROR: 502,
    ProviderStatus.UNAVAILABLE: 503,
    ProviderStatus.TIMEOUT: 504,
}
_ERROR_TYPE = {
    ProviderStatus.BAD_REQUEST: "invalid_request_error",
    ProviderStatus.UNAUTHORIZED: "upstream_error",
    ProviderStatus.RATE_LIMITED: "rate_limit_error",
    ProviderStatus.UPSTREAM_ERROR: "upstream_error",
    ProviderStatus.UNAVAILABLE: "upstream_error",
    ProviderStatus.TIMEOUT: "timeout_error",
}


def provider_error_response(exc: ProviderError) -> JSONResponse:
    http_status = _HTTP_STATUS.get(exc.status, 502)
    body = ErrorResponse(
        error=ErrorDetail(
            message=exc.message,
            type=_ERROR_TYPE.get(exc.status, "upstream_error"),
            code=exc.status.value,
        )
    )
    return JSONResponse(status_code=http_status, content=body.model_dump())


async def provider_error_handler(
    _request: Request, exc: ProviderError
) -> JSONResponse:
    return provider_error_response(exc)
