"""Model registry for GenAI-backed public models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    public_id: str
    request_id: str
    actual_id: str
    root_ai_type: str
    supports_reasoning: bool = False
    supports_prompt_tool_call: bool = True
    preferred_prompt_template: str = "strict"
    max_output_tokens: int = 4096


MODEL_SPECS = {
    "deepseek-r1": ModelSpec(
        public_id="deepseek-r1",
        request_id="deepseek-r1:671b",
        actual_id="deepseek-r1:671b",
        root_ai_type="xinference",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "deepseek-v3": ModelSpec(
        public_id="deepseek-v3",
        request_id="deepseek-v3:671b",
        actual_id="deepseek-v3:671b",
        root_ai_type="xinference",
        preferred_prompt_template="strict",
    ),
    "glm-5.1": ModelSpec(
        public_id="glm-5.1",
        request_id="chatglm",
        actual_id="glm-chat",
        root_ai_type="xinference",
        preferred_prompt_template="router",
    ),
    "minimax-m1": ModelSpec(
        public_id="minimax-m1",
        request_id="MiniMax-M1",
        actual_id="minimax",
        root_ai_type="xinference",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "qwen3.5-397b-a17b": ModelSpec(
        public_id="qwen3.5-397b-a17b",
        request_id="qwen-instruct",
        actual_id="qwen-instruct",
        root_ai_type="xinference",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "gpt-5.5": ModelSpec(
        public_id="gpt-5.5",
        request_id="GPT-5.5",
        actual_id="gpt-5.5-2026-04-24",
        root_ai_type="azure",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "gpt-5.4": ModelSpec(
        public_id="gpt-5.4",
        request_id="GPT-5.4",
        actual_id="gpt-5.4-2026-03-05",
        root_ai_type="azure",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "gpt-5.2": ModelSpec(
        public_id="gpt-5.2",
        request_id="GPT-5.2",
        actual_id="gpt-5.2-2025-12-11",
        root_ai_type="azure",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "gpt-5": ModelSpec(
        public_id="gpt-5",
        request_id="GPT-5",
        actual_id="gpt-5-2025-08-07",
        root_ai_type="azure",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "gpt-4.1": ModelSpec(
        public_id="gpt-4.1",
        request_id="GPT-4.1",
        actual_id="gpt-4.1-2025-04-14",
        root_ai_type="azure",
        preferred_prompt_template="strict",
    ),
    "gpt-4.1-mini": ModelSpec(
        public_id="gpt-4.1-mini",
        request_id="GPT-4.1-mini",
        actual_id="gpt-4.1-mini-2025-04-14",
        root_ai_type="azure",
        preferred_prompt_template="strict",
    ),
    "gpt-o4-mini": ModelSpec(
        public_id="gpt-o4-mini",
        request_id="o4-mini",
        actual_id="o4-mini-2025-04-16",
        root_ai_type="azure",
        preferred_prompt_template="strict",
    ),
    "gpt-o3": ModelSpec(
        public_id="gpt-o3",
        request_id="o3",
        actual_id="o3-2025-04-16",
        root_ai_type="azure",
        preferred_prompt_template="strict",
    ),
    "deepseek-v4-pro": ModelSpec(
        public_id="deepseek-v4-pro",
        request_id="deepseek-pro",
        actual_id="deepseek-pro",
        root_ai_type="xinference",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
    "deepseek-v4-flash": ModelSpec(
        public_id="deepseek-v4-flash",
        request_id="deepseek-chat",
        actual_id="deepseek-chat",
        root_ai_type="xinference",
        supports_reasoning=True,
        preferred_prompt_template="strict",
    ),
}


MODEL_ALIAS_LOOKUP: dict[str, ModelSpec] = {}
for spec in MODEL_SPECS.values():
    for alias in {spec.public_id, spec.request_id, spec.actual_id}:
        MODEL_ALIAS_LOOKUP[alias.lower()] = spec


def list_models() -> list[ModelSpec]:
    return list(MODEL_SPECS.values())


def resolve_model(model_name: str) -> ModelSpec:
    try:
        return MODEL_ALIAS_LOOKUP[model_name.lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unsupported model {model_name!r}. Supported models: {supported}") from exc
