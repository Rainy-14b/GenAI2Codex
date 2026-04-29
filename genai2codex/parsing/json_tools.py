"""Best-effort JSON extraction helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class ParseResult:
    raw_text: str
    parsed: dict | None
    error: str | None


def extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_json_object(text: str) -> ParseResult:
    cleaned = strip_code_fence(text)
    last_error = "No JSON object found"
    for candidate in (cleaned, extract_first_json_object(cleaned)):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = str(exc)
            continue
        if isinstance(parsed, dict):
            return ParseResult(raw_text=text, parsed=parsed, error=None)
        last_error = "Top-level JSON is not an object"
    return ParseResult(raw_text=text, parsed=None, error=last_error)
