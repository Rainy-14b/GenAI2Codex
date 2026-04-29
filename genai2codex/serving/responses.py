"""Serving for /v1/responses with Codex-oriented minimal compatibility."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator

from genai2codex.parsing.tool_parser import dump_tool_arguments
from genai2codex.protocol.openai.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponsesRequest,
    ResponsesResponse,
)
from genai2codex.logging_utils import get_logger, safe_json
from genai2codex.serving.actions import (
    assistant_action_to_history_message,
    normalize_response_input,
    normalized_messages_to_prompt_messages,
)
from genai2codex.serving.base import OpenAIServingBase

logger = get_logger(__name__)


class OpenAIServingResponses(OpenAIServingBase):
    def _convert_tools(self, request: ResponsesRequest) -> list[dict] | None:
        if not request.tools:
            return None
        converted: list[dict] = []
        for tool in request.tools:
            if not isinstance(tool, dict):
                continue
            tool_type = tool.get("type")
            if tool_type != "function":
                logger.info(
                    "Ignoring unsupported Responses tool type=%s payload=%s",
                    tool_type,
                    safe_json(tool),
                )
                continue

            # Support both Responses-style {"type":"function","name":...}
            # and Chat-style {"type":"function","function":{...}} payloads.
            function_payload = tool.get("function")
            if isinstance(function_payload, dict):
                name = function_payload.get("name")
                description = function_payload.get("description")
                parameters = function_payload.get("parameters", {})
            else:
                name = tool.get("name")
                description = tool.get("description")
                parameters = tool.get("parameters", {})

            if not isinstance(name, str) or not name:
                logger.info(
                    "Skipping malformed function tool payload=%s", safe_json(tool)
                )
                continue

            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters
                        if isinstance(parameters, dict)
                        else {},
                    },
                }
            )
        return converted or None

    def _build_request_messages(
        self, request: ResponsesRequest
    ) -> list[dict[str, str]]:
        history = self.load_response_history(request.previous_response_id)
        normalized = normalize_response_input(
            request.input, instructions=request.instructions
        )
        prompt_messages = normalized_messages_to_prompt_messages(normalized)
        messages = [*history, *prompt_messages]
        logger.debug(
            "Responses request normalized: model=%s previous_response_id=%s stream=%s tools=%s messages=%s",
            request.model,
            request.previous_response_id,
            request.stream,
            len(request.tools),
            safe_json(messages, limit=5000),
        )
        return messages

    def create_response(self, request: ResponsesRequest) -> ResponsesResponse:
        logger.info(
            "POST /v1/responses model=%s stream=%s previous_response_id=%s tool_choice=%s",
            request.model,
            request.stream,
            request.previous_response_id,
            safe_json(request.tool_choice),
        )
        messages = self._build_request_messages(request)
        prompt_result = self.build_prompt_result(
            messages=messages, tool_choice=request.tool_choice
        )
        result = self.generate_text(
            model_name=request.model,
            messages=prompt_result.messages,
            tools=self._convert_tools(request),
            max_tokens=request.max_output_tokens or request.max_tokens,
            tool_choice_constraints=prompt_result.tool_choice_constraints,
        )
        action = result.action
        if (
            action.type == "tool_call"
            and action.tool_name
            and action.arguments is not None
        ):
            tool_call = ResponseFunctionToolCall(
                name=action.tool_name,
                arguments=dump_tool_arguments(action.arguments),
            )
            output = [tool_call]
            output_text = ""
        else:
            content = action.content or result.text
            output = [
                ResponseOutputMessage(
                    content=[ResponseOutputText(text=content)],
                )
            ]
            output_text = content
        response = ResponsesResponse(
            model=request.model,
            previous_response_id=request.previous_response_id,
            output=output,
            output_text=output_text,
            usage={
                "input_tokens": 0,
                "output_tokens": result.usage["completion_tokens"],
                "total_tokens": result.usage["total_tokens"],
            },
        )
        stored_messages = [
            *prompt_result.messages,
            assistant_action_to_history_message(action),
        ]
        self.store_response_history(response.id, stored_messages)
        self.store_response(response)
        logger.info(
            "Responses result id=%s status=%s output_type=%s output_text_len=%s",
            response.id,
            response.status,
            response.output[0].type if response.output else "unknown",
            len(response.output_text),
        )
        logger.debug(
            "Responses payload: %s",
            safe_json(response.model_dump(mode="json"), limit=5000),
        )
        return response

    def stream_response(self, request: ResponsesRequest) -> Iterator[str]:
        try:
            response = self.create_response(request)
        except Exception as exc:
            logger.exception("Streaming response failed before first event")
            error_event = {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "message": str(exc),
                },
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return
        response_id = response.id
        created_at = int(time.time())
        logger.info(
            "Streaming response start id=%s model=%s", response_id, request.model
        )

        created_event = {
            "type": "response.created",
            "response": {
                "id": response_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": request.model,
                "previous_response_id": request.previous_response_id,
            },
        }
        yield f"data: {json.dumps(created_event, ensure_ascii=False)}\n\n"

        item = response.output[0]
        if item.type == "function_call":
            item_id = item.id
            call_id = item.call_id
            added_event = {
                "type": "response.output_item.added",
                "response_id": response_id,
                "output_index": 0,
                "item": item.model_dump(mode="json"),
            }
            yield f"data: {json.dumps(added_event, ensure_ascii=False)}\n\n"
            args_delta = {
                "type": "response.function_call_arguments.delta",
                "response_id": response_id,
                "item_id": item_id,
                "output_index": 0,
                "delta": item.arguments,
            }
            yield f"data: {json.dumps(args_delta, ensure_ascii=False)}\n\n"
            args_done = {
                "type": "response.function_call_arguments.done",
                "response_id": response_id,
                "item_id": item_id,
                "output_index": 0,
                "arguments": item.arguments,
                "name": item.name,
                "call_id": call_id,
            }
            yield f"data: {json.dumps(args_done, ensure_ascii=False)}\n\n"
            item_done = {
                "type": "response.output_item.done",
                "response_id": response_id,
                "output_index": 0,
                "item": item.model_dump(mode="json"),
            }
            yield f"data: {json.dumps(item_done, ensure_ascii=False)}\n\n"
        else:
            added_event = {
                "type": "response.output_item.added",
                "response_id": response_id,
                "output_index": 0,
                "item": item.model_dump(mode="json"),
            }
            yield f"data: {json.dumps(added_event, ensure_ascii=False)}\n\n"
            delta_event = {
                "type": "response.output_text.delta",
                "response_id": response_id,
                "item_id": item.id,
                "output_index": 0,
                "content_index": 0,
                "delta": item.content[0].text,
            }
            yield f"data: {json.dumps(delta_event, ensure_ascii=False)}\n\n"
            done_event = {
                "type": "response.output_text.done",
                "response_id": response_id,
                "item_id": item.id,
                "output_index": 0,
                "content_index": 0,
                "text": item.content[0].text,
            }
            yield f"data: {json.dumps(done_event, ensure_ascii=False)}\n\n"
            item_done = {
                "type": "response.output_item.done",
                "response_id": response_id,
                "output_index": 0,
                "item": item.model_dump(mode="json"),
            }
            yield f"data: {json.dumps(item_done, ensure_ascii=False)}\n\n"

        completed_event = {
            "type": "response.completed",
            "response": response.model_dump(mode="json"),
        }
        yield f"data: {json.dumps(completed_event, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        logger.info("Streaming response completed id=%s", response_id)

    def retrieve_response(self, response_id: str) -> ResponsesResponse | None:
        payload = self.get_response(response_id)
        if payload is None:
            logger.warning("Retrieve response miss id=%s", response_id)
            return None
        logger.info(
            "Retrieve response hit id=%s status=%s", response_id, payload.get("status")
        )
        return ResponsesResponse.model_validate(payload)

    def cancel_response(self, response_id: str) -> ResponsesResponse | None:
        payload = self.mark_response_cancelled(response_id)
        if payload is None:
            logger.warning("Cancel response miss id=%s", response_id)
            return None
        logger.info("Cancel response id=%s", response_id)
        return ResponsesResponse.model_validate(payload)
