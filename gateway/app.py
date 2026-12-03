# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application assembly."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api import chat, health, models
from .api.errors import provider_error_handler
from .config import Settings, get_settings
from .providers import ProviderRegistry
from .providers.errors import ProviderError
from .providers.vllm import VLLMProvider


def _build_registry(settings: Settings) -> ProviderRegistry:
    primary = VLLMProvider(
        settings.vllm_base_url,
        api_key=settings.vllm_api_key,
        request_timeout=settings.request_timeout_seconds,
        connect_timeout=settings.connect_timeout_seconds,
    )
    return ProviderRegistry(primary)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.registry = _build_registry(settings)
    try:
        yield
    finally:
        await app.state.registry.aclose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="LLM Governance Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_exception_handler(ProviderError, provider_error_handler)
    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(chat.router)
    return app


app = create_app()
