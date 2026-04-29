"""Serving for /v1/completions."""

from __future__ import annotations

from genai2codex.protocol.openai.completion import CompletionChoice, CompletionRequest, CompletionResponse
from genai2codex.serving.base import OpenAIServingBase


class OpenAIServingCompletion(OpenAIServingBase):
    def create_completion(self, request: CompletionRequest) -> CompletionResponse:
        if isinstance(request.prompt, list):
            prompt = "\n".join(request.prompt)
        else:
            prompt = request.prompt

        result = self.generate_text(
            model_name=request.model,
            messages=[{"role": "user", "content": prompt}],
            tools=None,
            max_tokens=request.max_tokens,
        )
        text = result.parsed_output.content or result.text
        return CompletionResponse(
            model=request.model,
            choices=[CompletionChoice(index=0, text=text)],
            usage=result.usage,
        )
