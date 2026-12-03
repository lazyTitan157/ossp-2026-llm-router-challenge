# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime configuration, loaded once from the environment.

Provider endpoints are declared here rather than hard-coded so the same image
runs against a local vLLM in development and a hosted provider in production by
changing environment variables alone.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- vLLM (primary, OpenAI-compatible self-hosted backend) ---
    vllm_base_url: str = Field(
        default="http://localhost:8000/v1",
        description="Base URL of the vLLM OpenAI-compatible server.",
    )
    vllm_api_key: Optional[str] = Field(
        default=None,
        description="Bearer token for vLLM, if the server requires one.",
    )
    vllm_served_model: str = Field(
        default="local-model",
        description="Model name the vLLM server advertises on /v1/models.",
    )

    # --- request handling ---
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    connect_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # --- service ---
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = Field(default="info")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
