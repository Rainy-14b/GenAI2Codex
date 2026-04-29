"""Thin upstream GenAI client and normalized event stream."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterator

import requests

from genai2codex.adapters.model_registry import resolve_model
from genai2codex.logging_utils import get_logger, safe_json


GENAI_URL = "https://genai.shanghaitech.edu.cn/htk/chat/start/chat"
logger = get_logger(__name__)


@dataclass
class GenAIEvent:
    type: str
    content: str | None = None
    reasoning: str | None = None
    upstream_model: str | None = None
    error: str | None = None


class GenAIClient:
    """Client for invoking the GenAI text streaming endpoint."""

    def __init__(self, token: str, timeout: int = 60) -> None:
        self.token = token
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Accept": "*/*, text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "application/json",
            "Origin": "https://genai.shanghaitech.edu.cn",
            "Referer": "https://genai.shanghaitech.edu.cn/dialogue",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
            ),
            "X-Access-Token": self.token,
            "sec-ch-ua": '"Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
        }

    def _build_payload(self, model: str, messages: list[dict], max_tokens: int) -> dict:
        spec = resolve_model(model)
        chat_info = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                chat_info = message.get("content", "")
                break
        return {
            "chatInfo": chat_info,
            "messages": messages,
            "type": "3",
            "stream": True,
            "aiType": spec.request_id,
            "aiSecType": "1",
            "promptTokens": 0,
            "rootAiType": spec.root_ai_type,
            "maxToken": max_tokens,
        }

    def stream_events(
        self,
        *,
        model: str,
        messages: list[dict],
        max_tokens: int = 4096,
    ) -> Iterator[GenAIEvent]:
        payload = self._build_payload(model=model, messages=messages, max_tokens=max_tokens)
        logger.debug(
            "GenAI upstream request: model=%s max_tokens=%s payload=%s",
            model,
            max_tokens,
            safe_json(payload, limit=4000),
        )
        try:
            response = requests.post(
                GENAI_URL,
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=self.timeout,
            )
            response.raise_for_status()
            logger.debug("GenAI upstream HTTP status: %s", response.status_code)
        except requests.RequestException as exc:
            logger.exception("GenAI upstream request failed: %s", exc)
            yield GenAIEvent(type="error", error=str(exc))
            return

        yielded_done = False
        chunk_count = 0
        content_chars = 0
        reasoning_chars = 0
        first_content_preview: str | None = None
        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8") if isinstance(line, bytes) else line
            if decoded.startswith("data:"):
                decoded = decoded[5:].strip()
            if not decoded:
                continue
            try:
                data = json.loads(decoded)
            except json.JSONDecodeError:
                continue

            if "choices" not in data or not data["choices"]:
                continue

            choice = data["choices"][0]
            delta = choice.get("delta", {})
            reasoning = delta.get("reasoning")
            content = delta.get("content")
            if reasoning is not None or content is not None:
                chunk_count += 1
                if reasoning:
                    reasoning_chars += len(reasoning)
                if content:
                    content_chars += len(content)
                    if first_content_preview is None and content.strip():
                        first_content_preview = content[:120]
                yield GenAIEvent(
                    type="delta",
                    content=content,
                    reasoning=reasoning,
                    upstream_model=data.get("model"),
                )
            if choice.get("finish_reason") is not None:
                yielded_done = True
                logger.debug(
                    "GenAI upstream stream finished: finish_reason=%s chunks=%s content_chars=%s reasoning_chars=%s first_content=%s",
                    choice.get("finish_reason"),
                    chunk_count,
                    content_chars,
                    reasoning_chars,
                    first_content_preview,
                )
                yield GenAIEvent(type="done", upstream_model=data.get("model"))
                break

        if not yielded_done:
            logger.debug(
                "GenAI upstream stream ended without explicit finish_reason: chunks=%s content_chars=%s reasoning_chars=%s first_content=%s",
                chunk_count,
                content_chars,
                reasoning_chars,
                first_content_preview,
            )
            yield GenAIEvent(type="done")

    def complete_text(self, *, model: str, messages: list[dict], max_tokens: int = 4096) -> str:
        parts: list[str] = []
        for event in self.stream_events(model=model, messages=messages, max_tokens=max_tokens):
            if event.type == "error":
                raise RuntimeError(event.error or "Unknown GenAI upstream error")
            if event.content:
                parts.append(event.content)
        output = "".join(parts)
        logger.debug(
            "GenAI upstream assembled text summary: len=%s preview=%s",
            len(output),
            output[:500],
        )
        return output
