# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible wire schemas.

Only the fields the gateway actually reasons about are modelled explicitly
(``model``, ``messages``, ``stream``, ``tools``).  Everything else a client
sends — ``temperature``, ``top_p``, ``response_format``, provider-specific
extensions — is preserved via ``extra="allow"`` and forwarded untouched, so a
caller that already works against OpenAI keeps working by changing only the
base URL.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    # content is a string for plain text, or a list of content parts for the
    # multimodal / tool-result shapes; both are forwarded as-is.
    content: Optional[Union[str, List[Dict[str, Any]]]] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: List[ChatMessage]
    stream: bool = False
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None

    def forward_payload(self) -> Dict[str, Any]:
        """Serialise back to the JSON body to send to a provider.

        ``exclude_unset`` keeps the forwarded body faithful to what the client
        sent — we never inject defaults a provider might reject.
        """

        return self.model_dump(exclude_unset=True, exclude_none=False)


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "gateway"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelCard] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: Optional[str] = None
    param: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
