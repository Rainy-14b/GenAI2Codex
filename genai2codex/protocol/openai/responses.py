"""Minimal OpenAI Responses API protocol models for Codex compatibility."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ResponseTextConfig(BaseModel):
    format: dict[str, Any] | None = None


class ResponseFunctionTool(BaseModel):
    type: Literal["function"] = "function"
    name: str
    description: str | None = None
    parameters: dict = Field(default_factory=dict)


class ResponseNamedToolChoice(BaseModel):
    type: Literal["function"] = "function"
    name: str


class ResponsesRequest(BaseModel):
    input: str | list[dict[str, Any]]
    model: str
    background: bool | None = False
    include: list[str] | None = None
    stream: bool = False
    store: bool | None = True
    max_output_tokens: int | None = None
    max_tokens: int | None = None
    max_tool_calls: int | None = None
    instructions: str | None = None
    metadata: dict[str, Any] | None = None
    previous_response_id: str | None = None
    parallel_tool_calls: bool | None = True
    temperature: float | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: Literal["none", "auto", "required"] | ResponseNamedToolChoice | dict | None = None
    text: ResponseTextConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_tool_choice(cls, data: Any) -> Any:
        if isinstance(data, dict) and "tool_choice" not in data and data.get("tools"):
            data["tool_choice"] = "auto"
        return data


class ResponseOutputText(BaseModel):
    type: Literal["output_text"] = "output_text"
    text: str
    annotations: list = Field(default_factory=list)


class ResponseOutputMessage(BaseModel):
    id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:12]}")
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[ResponseOutputText]
    status: Literal["completed"] = "completed"


class ResponseFunctionToolCall(BaseModel):
    id: str = Field(default_factory=lambda: f"fc_{uuid.uuid4().hex[:12]}")
    call_id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    type: Literal["function_call"] = "function_call"
    name: str
    arguments: str
    status: Literal["completed"] = "completed"


class ResponsesResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"resp_{uuid.uuid4().hex}")
    object: Literal["response"] = "response"
    created_at: int = Field(default_factory=lambda: int(time.time()))
    status: Literal["queued", "in_progress", "completed", "cancelled", "failed"] = "completed"
    previous_response_id: str | None = None
    model: str
    output: list[ResponseOutputMessage | ResponseFunctionToolCall]
    output_text: str
    usage: dict[str, int]
