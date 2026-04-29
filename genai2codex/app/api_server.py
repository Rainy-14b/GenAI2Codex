"""FastAPI application exposing OpenAI-compatible endpoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from genai2codex.logging_utils import get_logger, safe_json
from genai2codex.protocol.openai.chat_completion import ChatCompletionRequest
from genai2codex.protocol.openai.completion import CompletionRequest
from genai2codex.protocol.openai.responses import ResponsesRequest
from genai2codex.serving.chat_completion import OpenAIServingChat
from genai2codex.serving.completion import OpenAIServingCompletion
from genai2codex.serving.models import OpenAIModelServing
from genai2codex.serving.responses import OpenAIServingResponses

logger = get_logger(__name__)


def create_app(*, token: str) -> FastAPI:
    app = FastAPI(title="GenAI2Codex", version="0.1.0")

    model_serving = OpenAIModelServing(token=token)
    chat_serving = OpenAIServingChat(token=token)
    completion_serving = OpenAIServingCompletion(token=token)
    responses_serving = OpenAIServingResponses(token=token)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(model_serving.list_models_response().model_dump(mode="json"))

    @app.post("/v1/chat/completions")
    async def create_chat_completion(request: ChatCompletionRequest):
        try:
            logger.debug("HTTP chat request body: %s", safe_json(request.model_dump(mode="json"), limit=2000))
            if request.stream:
                return StreamingResponse(
                    chat_serving.stream_chat_completion(request),
                    media_type="text/event-stream",
                )
            response = chat_serving.create_chat_completion(request)
        except Exception as exc:
            logger.exception("Chat completion failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse(response.model_dump(mode="json"))

    @app.post("/v1/completions")
    async def create_completion(request: CompletionRequest):
        try:
            logger.debug("HTTP completion request body: %s", safe_json(request.model_dump(mode="json"), limit=2000))
            response = completion_serving.create_completion(request)
        except Exception as exc:
            logger.exception("Completion failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse(response.model_dump(mode="json"))

    @app.post("/v1/responses")
    async def create_response(request: ResponsesRequest):
        try:
            logger.debug("HTTP responses request body: %s", safe_json(request.model_dump(mode="json"), limit=2000))
            if request.stream:
                return StreamingResponse(
                    responses_serving.stream_response(request),
                    media_type="text/event-stream",
                )
            response = responses_serving.create_response(request)
        except Exception as exc:
            logger.exception("Responses request failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse(response.model_dump(mode="json"))

    @app.get("/v1/responses/{response_id}")
    async def retrieve_response(response_id: str):
        response = responses_serving.retrieve_response(response_id)
        if response is None:
            raise HTTPException(status_code=404, detail=f"Response with id {response_id} not found")
        return JSONResponse(response.model_dump(mode="json"))

    @app.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(response_id: str):
        response = responses_serving.cancel_response(response_id)
        if response is None:
            raise HTTPException(status_code=404, detail=f"Response with id {response_id} not found")
        return JSONResponse(response.model_dump(mode="json"))

    return app
