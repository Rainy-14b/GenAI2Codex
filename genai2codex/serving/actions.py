"""Shared message normalization and assistant action helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from genai2codex.parsing.tool_parser import ParsedAssistantOutput


@dataclass
class NormalizedMessage:
    role: str
    content: str
    tool_call_id: str | None = None
    tool_name: str | None = None


@dataclass
class AssistantAction:
    type: str
    content: str = ""
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    raw_text: str = ""
    finish_reason: str = "stop"


@dataclass
class ToolChoiceConstraints:
    mode: str = "auto"
    required_tool_name: str | None = None


@dataclass
class PromptBuildResult:
    messages: list[dict[str, str]]
    tool_choice_constraints: ToolChoiceConstraints = field(
        default_factory=ToolChoiceConstraints
    )


def coerce_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"text", "input_text", "output_text"}:
                text = part.get("text")
                if isinstance(text, str) and text:
                    text_parts.append(text)
        return "\n".join(text_parts)
    return ""


def normalize_chat_messages(messages: list[dict[str, Any]]) -> list[NormalizedMessage]:
    normalized: list[NormalizedMessage] = []
    for message in messages:
        role = str(message.get("role", "user"))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function", {})
                if not isinstance(function, dict):
                    function = {}
                normalized.append(
                    NormalizedMessage(
                        role="assistant",
                        content="",
                        tool_call_id=tool_call.get("id"),
                        tool_name=function.get("name"),
                    )
                )
            continue

        content = coerce_text_content(message.get("content"))
        if role == "tool":
            normalized.append(
                NormalizedMessage(
                    role="tool",
                    content=content,
                    tool_call_id=message.get("tool_call_id"),
                    tool_name=message.get("name"),
                )
            )
            continue
        normalized.append(NormalizedMessage(role=role, content=content))
    return normalized


def normalize_response_input(
    input_value: str | list[dict[str, Any]],
    *,
    instructions: str | None = None,
) -> list[NormalizedMessage]:
    normalized: list[NormalizedMessage] = []
    if instructions:
        normalized.append(NormalizedMessage(role="system", content=instructions))
    if isinstance(input_value, str):
        normalized.append(NormalizedMessage(role="user", content=input_value))
        return normalized

    for item in input_value:
        item_type = item.get("type")
        if item_type == "function_call_output":
            output = item.get("output")
            normalized.append(
                NormalizedMessage(
                    role="tool",
                    content=coerce_text_content(output) if not isinstance(output, str) else output,
                    tool_call_id=item.get("call_id"),
                    tool_name=item.get("name"),
                )
            )
            continue

        role = str(item.get("role", "user"))
        content = coerce_text_content(item.get("content"))
        if role == "assistant" and item_type == "function_call":
            normalized.append(
                NormalizedMessage(
                    role="assistant",
                    content="",
                    tool_call_id=item.get("call_id"),
                    tool_name=item.get("name"),
                )
            )
            continue
        normalized.append(NormalizedMessage(role=role, content=content))
    return normalized


def normalized_messages_to_prompt_messages(
    messages: list[NormalizedMessage],
) -> list[dict[str, str]]:
    prompt_messages: list[dict[str, str]] = []
    for message in messages:
        if message.role == "assistant" and message.tool_name:
            prompt_messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"[assistant_tool_call name={message.tool_name}"
                        f"{' id=' + message.tool_call_id if message.tool_call_id else ''}]"
                    ),
                }
            )
            continue
        if message.role == "tool":
            label = message.tool_name or "tool"
            prompt_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[tool_result name={label}"
                        f"{' id=' + message.tool_call_id if message.tool_call_id else ''}]\n"
                        f"{message.content}"
                    ).strip(),
                }
            )
            continue
        prompt_messages.append({"role": message.role, "content": message.content})
    return prompt_messages


def assistant_action_to_history_message(action: AssistantAction) -> dict[str, str]:
    if action.type == "tool_call" and action.tool_name and action.arguments is not None:
        return {
            "role": "assistant",
            "content": (
                f"[assistant_tool_call name={action.tool_name}]"
                f"\n{json.dumps(action.arguments, ensure_ascii=False, separators=(',', ':'))}"
            ),
        }
    return {"role": "assistant", "content": action.content}


def build_assistant_action(parsed: ParsedAssistantOutput, raw_text: str) -> AssistantAction:
    if parsed.mode == "tool_call" and parsed.tool_name and parsed.arguments is not None:
        return AssistantAction(
            type="tool_call",
            tool_name=parsed.tool_name,
            arguments=parsed.arguments,
            raw_text=raw_text,
            finish_reason="tool_calls",
        )
    content = parsed.content if parsed.content is not None else raw_text
    return AssistantAction(
        type="message",
        content=content,
        raw_text=raw_text,
        finish_reason="stop",
    )
