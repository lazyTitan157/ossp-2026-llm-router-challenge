# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Provider adapters: one uniform interface over heterogeneous model backends."""

from .base import ChatResult, Provider, ProviderHealth
from .errors import ProviderError, ProviderStatus
from .registry import ProviderRegistry

__all__ = [
    "ChatResult",
    "Provider",
    "ProviderHealth",
    "ProviderError",
    "ProviderStatus",
    "ProviderRegistry",
]
