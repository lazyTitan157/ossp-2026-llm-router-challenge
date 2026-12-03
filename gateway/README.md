<!--
SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
SPDX-License-Identifier: Apache-2.0
-->

# LLM Governance Gateway

An OpenAI-compatible control plane in front of one or more model providers.

The design bet is that individual providers already route, cache and guardrail
well, so a *proxy* adds little. The value is in what a provider structurally
**cannot** do, because it only ever sees one request at a time: reason about a
whole **agent session** (a multi-hop tool-use chain) and enforce an
organisation's security, cost and audit policy before a request leaves the
building.

## Scope

Two axes are built deep; the rest exist to make those two usable.

- **Agent-aware governance** (core differentiator): per-session spend
  aggregation, multi-hop budget caps, loop/runaway detection, per-tenant tool
  allowlists.
- **Data-boundary controls**: outbound PII masking with a *pluggable* detection
  engine — a lightweight regex + checksum engine ships in-tree; heavier
  NER-based engines (e.g. Presidio) slot in behind the same adapter interface.

Standard, intentionally not differentiated: OpenAI-compatible API, multi-provider
failover with a circuit breaker, semantic cache (pgvector), request/session
observability.

## Status — Milestone W1

Implemented: OpenAI-compatible `POST /v1/chat/completions` (non-streaming and
SSE) and `/v1/models`, a provider-neutral adapter interface with a vLLM adapter,
a normalised error taxonomy, and liveness/readiness probes.

Not yet wired: authentication, session governance, cache, PII masking,
persistence, observability. These land in later milestones behind the interfaces
already in place.

## Run locally

```console
python3 -m venv .venv-gateway
.venv-gateway/bin/pip install -r gateway/requirements.txt

# point at any OpenAI-compatible backend (vLLM, Ollama, LocalAI, ...)
export GATEWAY_VLLM_BASE_URL=http://localhost:8000/v1
export GATEWAY_VLLM_SERVED_MODEL=my-model

.venv-gateway/bin/uvicorn gateway.app:app --host 0.0.0.0 --port 8080
```

Any OpenAI client works by changing only the base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
client.chat.completions.create(
    model="my-model",
    messages=[{"role": "user", "content": "hello"}],
)
```

## Test

```console
PYTHONPATH=. .venv-gateway/bin/python -m pytest tests/gw -q
```
