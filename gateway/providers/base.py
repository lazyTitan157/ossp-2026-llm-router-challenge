# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""The abstract provider contract.

A provider is anything the gateway can route a chat completion to: a hosted API
(Anthropic), a self-hosted server (vLLM), or a test double.  The contract is
deliberately narrow — one non-streaming call, one streaming call, one health
probe — so that failover, the circuit breaker and observability can treat every
backend identically.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Optional


@dataclass(frozen=True)
class ChatResult:
    """The outcome of a non-streaming completion, normalised for the caller.

    ``raw`` is the provider's own JSON response, forwarded to the client
    verbatim so the OpenAI-compatible shape is preserved.  The broken-out
    fields are what the governance and billing layers read, so they never have
    to parse provider-specific response bodies.
    """

    provider: str
    model: str
    raw: Dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ProviderHealth:
    """A point-in-time health reading used by the circuit breaker."""

    name: str
    healthy: bool
    detail: str = ""
    latency_ms: Optional[float] = None
    checked_at: float = field(default=0.0)


class Provider(abc.ABC):
    """Uniform interface over one model backend."""

    #: Stable identifier used in config, logs and metrics (e.g. ``"vllm"``).
    name: str

    @abc.abstractmethod
    async def chat(self, payload: Dict[str, Any]) -> ChatResult:
        """Run one non-streaming chat completion.

        ``payload`` is the OpenAI-shaped request body.  Implementations must
        raise :class:`~gateway.providers.errors.ProviderError` (never a raw
        transport exception) so the control plane can act on a normalised
        failure.
        """

    @abc.abstractmethod
    def stream(self, payload: Dict[str, Any]) -> AsyncIterator[bytes]:
        """Run one streaming chat completion.

        Yields raw Server-Sent Events chunks (``b"data: {...}\\n\\n"``) exactly
        as the provider emits them, for transparent pass-through to the client.
        Returns an async iterator; implementations are ``async def`` generators.
        """

    @abc.abstractmethod
    async def health(self) -> ProviderHealth:
        """Probe the backend and report whether it is currently usable."""

    async def aclose(self) -> None:
        """Release any held resources (connection pools). Optional override."""
