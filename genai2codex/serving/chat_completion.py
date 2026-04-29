"""Serving for /v1/chat/completions."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator

from genai2codex.parsing.tool_parser import dump_tool_arguments
from genai2codex.protocol.openai.chat_completion import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from genai2codex.protocol.openai.common import ToolCall, ToolCallFunction
from genai2codex.logging_utils import get_logger, safe_json
from genai2codex.serving.actions import normalize_chat_messages, normalized_messages_to_prompt_messages
from genai2codex.serving.base import OpenAIServingBase

logger = get_logger(__name__)


class OpenAIServingChat(OpenAIServingBase):
    def _convert_tool_param(self, tool: object) -> dict:
        if hasattr(tool, "model_dump"):
            return tool.model_dump(mode="json")
        return dict(tool)

    def _build_request_messages(self, request: ChatCompletionRequest) -> list[dict[str, str]]:
        normalized = normalize_chat_messages(request.messages)
        messages = normalized_messages_to_prompt_messages(normalized)
        logger.debug(
            "Chat request normalized: model=%s stream=%s tools=%s messages=%s",
            request.model,
            request.stream,
            len(request.tools or []),
            safe_json(messages, limit=5000),
        )
        return messages

    def create_chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        logger.info(
            "POST /v1/chat/completions model=%s stream=%s tool_choice=%s",
            request.model,
            request.stream,
            safe_json(request.tool_choice),
        )
        tools = [self._convert_tool_param(tool) for tool in request.tools or []]
        messages = self._build_request_messages(request)
        prompt_result = self.build_prompt_result(messages=messages, tool_choice=request.tool_choice)
        result = self.generate_text(
            model_name=request.model,
            messages=prompt_result.messages,
            tools=tools or None,
            max_tokens=request.max_tokens,
            tool_choice_constraints=prompt_result.tool_choice_constraints,
        )
        action = result.action
        if action.type == "tool_call" and action.tool_name and action.arguments is not None:
            message = ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex[:12]}",
                        function=ToolCallFunction(
                            name=action.tool_name,
                            arguments=dump_tool_arguments(action.arguments),
                        ),
                    )
                ],
            )
            finish_reason = "tool_calls"
        elif action.type == "message":
            message = ChatMessage(role="assistant", content=action.content)
            finish_reason = "stop"
        else:
            message = ChatMessage(role="assistant", content=result.text)
            finish_reason = "stop"

        return ChatCompletionResponse(
            model=request.model,
            choices=[ChatCompletionChoice(index=0, message=message, finish_reason=finish_reason)],
            usage=result.usage,
        )

    def stream_chat_completion(self, request: ChatCompletionRequest) -> Iterator[str]:
        response = self.create_chat_completion(request)
        response_id = response.id
        created = int(time.time())
        message = response.choices[0].message
        logger.info("Streaming chat completion start id=%s model=%s", response_id, request.model)
        if message.tool_calls:
            delta = ChatCompletionDelta(
                role="assistant",
                tool_calls=[
                    {
                        "index": 0,
                        "id": message.tool_calls[0].id,
                        "type": "function",
                        "function": {
                            "name": message.tool_calls[0].function.name,
                            "arguments": message.tool_calls[0].function.arguments,
                        },
                    }
                ],
            )
            chunk = ChatCompletionChunk(
                id=response_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(index=0, delta=delta, finish_reason=None)],
            )
            yield f"data: {json.dumps(chunk.model_dump(mode='json'), ensure_ascii=False)}\n\n"
            final_chunk = ChatCompletionChunk(
                id=response_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(index=0, delta=ChatCompletionDelta(), finish_reason="tool_calls")],
            )
            yield f"data: {json.dumps(final_chunk.model_dump(mode='json'), ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            logger.info("Streaming chat completion completed id=%s finish_reason=tool_calls", response_id)
            return

        content = message.content or ""
        first_chunk = ChatCompletionChunk(
            id=response_id,
            created=created,
            model=request.model,
            choices=[ChatCompletionChunkChoice(index=0, delta=ChatCompletionDelta(role="assistant"), finish_reason=None)],
        )
        yield f"data: {json.dumps(first_chunk.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        if content:
            content_chunk = ChatCompletionChunk(
                id=response_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(index=0, delta=ChatCompletionDelta(content=content), finish_reason=None)],
            )
            yield f"data: {json.dumps(content_chunk.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        final_chunk = ChatCompletionChunk(
            id=response_id,
            created=created,
            model=request.model,
            choices=[ChatCompletionChunkChoice(index=0, delta=ChatCompletionDelta(), finish_reason="stop")],
        )
        yield f"data: {json.dumps(final_chunk.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        logger.info("Streaming chat completion completed id=%s finish_reason=stop", response_id)
