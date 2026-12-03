# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""A provider-neutral error taxonomy.

Every backend fails in its own vocabulary — HTTP status codes, SDK exceptions,
connection resets.  Adapters translate those into this small enum so the
circuit breaker and the failover logic (added in later milestones) can make
decisions without knowing which provider raised the error.
"""

from __future__ import annotations

import enum
from typing import Optional


class ProviderStatus(enum.Enum):
    """Why a provider call failed, in terms the control plane cares about."""

    # The request reached the provider and it rejected the request itself
    # (bad params, context too long).  Retrying or failing over will not help.
    BAD_REQUEST = "bad_request"
    # Auth failed for this provider's credentials.  Not retryable here.
    UNAUTHORIZED = "unauthorized"
    # Provider is up but is shedding load / we hit its rate limit.  A different
    # provider may still succeed, so this is a failover trigger.
    RATE_LIMITED = "rate_limited"
    # Provider returned 5xx or behaved incorrectly.  Failover candidate.
    UPSTREAM_ERROR = "upstream_error"
    # Could not reach the provider at all (DNS, connect, reset).  Failover
    # candidate and the strongest signal for the circuit breaker.
    UNAVAILABLE = "unavailable"
    # The call exceeded the gateway's own deadline.  Failover candidate.
    TIMEOUT = "timeout"

    @property
    def is_retryable_elsewhere(self) -> bool:
        """True when trying a *different* provider could plausibly succeed."""

        return self in {
            ProviderStatus.RATE_LIMITED,
            ProviderStatus.UPSTREAM_ERROR,
            ProviderStatus.UNAVAILABLE,
            ProviderStatus.TIMEOUT,
        }


class ProviderError(Exception):
    """A normalised failure from a provider adapter."""

    def __init__(
        self,
        status: ProviderStatus,
        message: str,
        *,
        provider: str,
        http_status: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.provider = provider
        self.http_status = http_status

    def __str__(self) -> str:
        return f"[{self.provider}:{self.status.value}] {self.message}"
