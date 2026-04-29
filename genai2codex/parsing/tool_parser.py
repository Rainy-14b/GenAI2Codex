"""Internal tool-call parsing and normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass

from genai2codex.parsing.json_tools import ParseResult, parse_json_object


@dataclass
class ParsedAssistantOutput:
    mode: str
    content: str | None = None
    tool_name: str | None = None
    arguments: dict | None = None
    parse_error: str | None = None
    raw_text: str = ""


def parse_assistant_output(
    text: str,
) -> ParsedAssistantOutput:
    parse_result: ParseResult = parse_json_object(text)
    if not parse_result.parsed:
        return ParsedAssistantOutput(
            mode="text",
            content=text,
            parse_error=parse_result.error,
            raw_text=text,
        )

    parsed = parse_result.parsed
    action = parsed.get("action")
    if action == "tool_call":
        tool_name = parsed.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name:
            return ParsedAssistantOutput(
                mode="text",
                content=text,
                parse_error="Tool call tool_name must be a non-empty string",
                raw_text=text,
            )
        arguments = parsed.get("arguments")
        if not isinstance(arguments, dict):
            return ParsedAssistantOutput(
                mode="text",
                content=text,
                parse_error="Tool call arguments must be an object",
                raw_text=text,
            )
        return ParsedAssistantOutput(
            mode="tool_call",
            tool_name=tool_name,
            arguments=arguments,
            raw_text=text,
        )

    if action == "final_answer":
        content = parsed.get("content")
        if isinstance(content, str):
            return ParsedAssistantOutput(mode="final_answer", content=content, raw_text=text)

    return ParsedAssistantOutput(
        mode="text",
        content=text,
        parse_error="Unsupported action schema",
        raw_text=text,
    )


def dump_tool_arguments(arguments: dict) -> str:
    return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
