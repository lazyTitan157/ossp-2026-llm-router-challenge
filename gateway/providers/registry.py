# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Holds the live provider instances for the running gateway.

In this milestone the registry has a single primary provider; the failover
chain and per-model routing are layered on top of it in later milestones
without changing this interface.
"""

from __future__ import annotations

from typing import Dict, List

from .base import Provider


class ProviderRegistry:
    def __init__(self, primary: Provider) -> None:
        self._providers: Dict[str, Provider] = {primary.name: primary}
        self._primary_name = primary.name

    def register(self, provider: Provider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str) -> Provider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"등록되지 않은 provider: {name}") from exc

    @property
    def primary(self) -> Provider:
        return self._providers[self._primary_name]

    def all(self) -> List[Provider]:
        return list(self._providers.values())

    async def aclose(self) -> None:
        for provider in self._providers.values():
            await provider.aclose()
