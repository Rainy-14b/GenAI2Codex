"""Serving for /v1/models."""

from __future__ import annotations

import json
from pathlib import Path

from genai2codex.protocol.openai.models import LocalModelsResponse
from genai2codex.serving.base import OpenAIServingBase


class OpenAIModelServing(OpenAIServingBase):
    def _models_json_path(self) -> Path:
        return Path(__file__).resolve().parents[2] / "models.json"

    def _reasoning_options(self, level: str) -> list[dict[str, str]]:
        if level == "none":
            return [{"effort": "none", "description": "Instant"}]
        return [{"effort": level, "description": "Thinking"}]

    def list_models_response(self) -> LocalModelsResponse:
        payload = json.loads(self._models_json_path().read_text(encoding="utf-8"))
        base = payload["base"]
        model_specs = payload["models"]
        models = []
        for index, spec in enumerate(model_specs, start=10):
            models.append(
                {
                    "slug": spec["slug"],
                    "display_name": spec["display_name"],
                    "description": spec["description"],
                    "default_reasoning_level": spec["reasoning"],
                    "supported_reasoning_levels": self._reasoning_options(spec["reasoning"]),
                    "visibility": "list" if spec["available"] else "hide",
                    "priority": index,
                    "context_window": spec["context_window"],
                    **base,
                }
            )
        return LocalModelsResponse.model_validate({"models": models})
