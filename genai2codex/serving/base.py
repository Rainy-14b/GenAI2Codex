"""Shared serving helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from genai2codex.adapters.genai_client import GenAIClient
from genai2codex.adapters.model_registry import ModelSpec, list_models, resolve_model
from genai2codex.logging_utils import get_logger, safe_json
from genai2codex.parsing.tool_parser import ParsedAssistantOutput, parse_assistant_output
from genai2codex.prompting.templates import build_messages_with_tool_prompt
from genai2codex.serving.actions import (
    AssistantAction,
    PromptBuildResult,
    ToolChoiceConstraints,
    build_assistant_action,
)

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    model: str
    text: str
    parsed_output: ParsedAssistantOutput
    action: AssistantAction
    usage: dict[str, int]


class OpenAIServingBase:
    def __init__(self, token: str) -> None:
        self.token = token
        self.client = GenAIClient(token=token)
        self.response_history_store: dict[str, list[dict[str, str]]] = {}
        self.response_store: dict[str, dict[str, Any]] = {}

    def show_available_models(self) -> list[ModelSpec]:
        return list_models()

    def resolve_model(self, model_name: str) -> ModelSpec:
        return resolve_model(model_name)

    def build_upstream_messages(
        self,
        *,
        model_name: str,
        messages: list[dict],
        tools: list[dict] | None,
        tool_choice_constraints: ToolChoiceConstraints | None = None,
    ) -> list[dict]:
        spec = self.resolve_model(model_name)
        template = spec.preferred_prompt_template
        injected_tools = tools if tools else None
        normalized_messages = self._apply_tool_choice_system_message(
            messages=messages,
            constraints=tool_choice_constraints or ToolChoiceConstraints(),
        )
        upstream_messages = build_messages_with_tool_prompt(
            template_name=template,
            messages=normalized_messages,
            tools=injected_tools,
        )
        logger.debug(
            "Built upstream messages: model=%s template=%s tool_constraints=%s messages=%s",
            model_name,
            template,
            safe_json((tool_choice_constraints or ToolChoiceConstraints()).__dict__),
            safe_json(upstream_messages, limit=5000),
        )
        return upstream_messages

    def generate_text(
        self,
        *,
        model_name: str,
        messages: list[dict],
        tools: list[dict] | None,
        max_tokens: int | None,
        tool_choice_constraints: ToolChoiceConstraints | None = None,
    ) -> GenerationResult:
        spec = self.resolve_model(model_name)
        upstream_messages = self.build_upstream_messages(
            model_name=model_name,
            messages=messages,
            tools=tools,
            tool_choice_constraints=tool_choice_constraints,
        )
        logger.info(
            "Generate text: model=%s preferred_template=%s tools=%s max_tokens=%s",
            model_name,
            spec.preferred_prompt_template,
            len(tools or []),
            max_tokens or spec.max_output_tokens,
        )
        output_text = self.client.complete_text(
            model=model_name,
            messages=upstream_messages,
            max_tokens=max_tokens or spec.max_output_tokens,
        )
        parsed_output = parse_assistant_output(output_text)
        action = build_assistant_action(parsed_output, output_text)
        logger.debug(
            "Parsed assistant output: mode=%s tool_name=%s parse_error=%s action=%s raw=%s",
            parsed_output.mode,
            parsed_output.tool_name,
            parsed_output.parse_error,
            safe_json(action.__dict__),
            output_text[:4000],
        )
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": max(len(output_text), len(parsed_output.content or "")),
            "total_tokens": max(len(output_text), len(parsed_output.content or "")),
        }
        return GenerationResult(
            model=model_name,
            text=output_text,
            parsed_output=parsed_output,
            action=action,
            usage=usage,
        )

    def build_tool_choice_constraints(self, tool_choice: Any) -> ToolChoiceConstraints:
        if tool_choice is None:
            return ToolChoiceConstraints(mode="auto")
        if tool_choice == "none":
            return ToolChoiceConstraints(mode="none")
        if tool_choice == "required":
            return ToolChoiceConstraints(mode="required")
        if tool_choice == "auto":
            return ToolChoiceConstraints(mode="auto")
        if isinstance(tool_choice, dict):
            name = tool_choice.get("name")
            if not name and isinstance(tool_choice.get("function"), dict):
                name = tool_choice["function"].get("name")
            if name:
                return ToolChoiceConstraints(mode="named", required_tool_name=name)
        if hasattr(tool_choice, "name"):
            return ToolChoiceConstraints(mode="named", required_tool_name=getattr(tool_choice, "name"))
        if hasattr(tool_choice, "function") and hasattr(tool_choice.function, "name"):
            return ToolChoiceConstraints(
                mode="named",
                required_tool_name=getattr(tool_choice.function, "name"),
            )
        return ToolChoiceConstraints(mode="auto")

    def build_prompt_result(
        self,
        *,
        messages: list[dict[str, str]],
        tool_choice: Any,
    ) -> PromptBuildResult:
        return PromptBuildResult(
            messages=messages,
            tool_choice_constraints=self.build_tool_choice_constraints(tool_choice),
        )

    def _apply_tool_choice_system_message(
        self,
        *,
        messages: list[dict[str, str]],
        constraints: ToolChoiceConstraints,
    ) -> list[dict[str, str]]:
        if constraints.mode == "auto":
            return messages

        instruction = ""
        if constraints.mode == "none":
            instruction = "工具调用被禁止。你必须输出 final_answer，不能输出 tool_call。"
        elif constraints.mode == "required":
            instruction = "本轮必须调用一个工具。你必须输出 tool_call，不能输出 final_answer。"
        elif constraints.mode == "named" and constraints.required_tool_name:
            instruction = (
                "本轮必须调用指定工具。"
                f"你必须输出 tool_call，且 tool_name 必须是 {constraints.required_tool_name}。"
            )
        if not instruction:
            return messages

        normalized = list(messages)
        if normalized and normalized[0].get("role") == "system":
            merged = f"{normalized[0].get('content', '')}\n\n{instruction}".strip()
            normalized[0] = {"role": "system", "content": merged}
            return normalized
        return [{"role": "system", "content": instruction}, *normalized]

    def store_response_history(self, response_id: str, messages: list[dict[str, str]]) -> None:
        if not hasattr(self, "response_history_store"):
            self.response_history_store = {}
        self.response_history_store[response_id] = list(messages)

    def load_response_history(self, response_id: str | None) -> list[dict[str, str]]:
        if not hasattr(self, "response_history_store"):
            self.response_history_store = {}
        if not response_id:
            return []
        return list(self.response_history_store.get(response_id, []))

    def store_response(self, response: Any) -> None:
        if not hasattr(self, "response_store"):
            self.response_store = {}
        self.response_store[response.id] = response.model_dump(mode="json")

    def get_response(self, response_id: str) -> dict[str, Any] | None:
        if not hasattr(self, "response_store"):
            self.response_store = {}
        return self.response_store.get(response_id)

    def mark_response_cancelled(self, response_id: str) -> dict[str, Any] | None:
        response = self.get_response(response_id)
        if response is None:
            return None
        response["status"] = "cancelled"
        self.response_store[response_id] = response
        return response
