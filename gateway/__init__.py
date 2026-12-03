# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Agent-aware LLM governance gateway.

An OpenAI-compatible control plane that sits in front of one or more model
providers.  Unlike a plain proxy, the gateway reasons about whole *agent
sessions* (multi-hop tool-use chains), not isolated requests: it aggregates
spend across a session, caps runaway loops, and enforces per-tenant policy
before a request ever reaches a provider.
"""

__version__ = "0.1.0"
