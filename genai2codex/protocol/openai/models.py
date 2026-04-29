"""Codex-compatible local model metadata protocol."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ReasoningOption(BaseModel):
    effort: str
    description: str


class TruncationPolicy(BaseModel):
    mode: str
    limit: int


class LocalModelSpec(BaseModel):
    slug: str
    display_name: str
    description: str
    default_reasoning_level: str
    supported_reasoning_levels: list[ReasoningOption]
    visibility: str
    priority: int
    context_window: int
    shell_type: str
    supported_in_api: bool
    additional_speed_tiers: list[Any] = Field(default_factory=list)
    availability_nux: Any = None
    upgrade: Any = None
    base_instructions: str = ""
    model_messages: Any = None
    supports_reasoning_summaries: bool = False
    default_reasoning_summary: str = "auto"
    support_verbosity: bool = False
    default_verbosity: Any = None
    apply_patch_tool_type: Any = None
    web_search_tool_type: str = "text"
    truncation_policy: TruncationPolicy
    supports_parallel_tool_calls: bool = False
    supports_image_detail_original: bool = False
    max_context_window: int | None = None
    auto_compact_token_limit: int | None = None
    effective_context_window_percent: int = 95
    experimental_supported_tools: list[Any] = Field(default_factory=list)
    input_modalities: list[str] = Field(default_factory=lambda: ["text"])
    supports_search_tool: bool = False


class LocalModelsResponse(BaseModel):
    models: list[LocalModelSpec]
