# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""The OpenAI-compatible ``/v1/models`` discovery endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..config import Settings, get_settings
from ..providers import ProviderRegistry
from ..schemas import ModelCard, ModelList
from .deps import get_registry

router = APIRouter()


@router.get("/v1/models", response_model=ModelList)
async def list_models(
    registry: ProviderRegistry = Depends(get_registry),
    settings: Settings = Depends(get_settings),
) -> ModelList:
    # One card per served model.  As the routing table grows this reports the
    # logical model names clients may request, not the physical backends.
    cards = [
        ModelCard(id=settings.vllm_served_model, owned_by=provider.name)
        for provider in registry.all()
    ]
    return ModelList(data=cards)
