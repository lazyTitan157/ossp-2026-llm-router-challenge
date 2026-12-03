# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Liveness and provider readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ..providers import ProviderRegistry
from .deps import get_registry

router = APIRouter()


@router.get("/healthz")
async def liveness() -> dict:
    return {"status": "ok"}


@router.get("/readyz")
async def readiness(
    registry: ProviderRegistry = Depends(get_registry),
) -> JSONResponse:
    checks = [await provider.health() for provider in registry.all()]
    ready = any(check.healthy for check in checks)
    body = {
        "ready": ready,
        "providers": [
            {
                "name": check.name,
                "healthy": check.healthy,
                "detail": check.detail,
                "latency_ms": check.latency_ms,
            }
            for check in checks
        ],
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)
