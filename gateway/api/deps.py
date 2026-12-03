# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared request dependencies."""

from __future__ import annotations

from fastapi import Request

from ..providers import ProviderRegistry


def get_registry(request: Request) -> ProviderRegistry:
    return request.app.state.registry
