"""Gemini helper with strict JSON parsing.

Gemini is used here as an agentic control plane rather than as the final answer
model: it rewrites vague user intent, chooses routing decisions, and produces
structured training examples. JSON enforcement keeps those decisions auditable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from src.settings import get_settings


class GeminiConfigurationError(RuntimeError):
    """Raised when Gemini is needed but no API key has been configured."""


@dataclass
class GeminiJsonClient:
    """Thin wrapper around the Gemini SDK that always returns parsed JSON."""

    model_name: str | None = None

    def __post_init__(self) -> None:
        settings = get_settings()
        self.model_name = self.model_name or settings.gemini_model
        self._api_key = settings.gemini_api_key
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if not self._api_key:
            raise GeminiConfigurationError("GEMINI_API_KEY is not configured.")
        if self._model is None:
            import google.generativeai as genai

            genai.configure(api_key=self._api_key)
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    @staticmethod
    def _extract_json(text: str) -> Any:
        """Parse JSON even when the API wraps it in markdown fences."""

        cleaned = text.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            cleaned = fenced.group(1).strip()
        return json.loads(cleaned)

    async def generate_json(self, prompt: str, fallback: Any | None = None) -> Any:
        """Return parsed JSON, optionally falling back during offline demos."""

        import time as _time

        from src.monitoring import activity_log as telemetry

        started = _time.perf_counter()
        try:
            model = self._load_model()
            response = await model.generate_content_async(
                prompt,
                generation_config={
                    "temperature": 0.1,
                    "response_mime_type": "application/json",
                },
            )
            result = self._extract_json(response.text or "{}")
            telemetry.emit(
                "gemini.called",
                duration_ms=(_time.perf_counter() - started) * 1000,
                model=self.model_name,
                prompt_chars=len(prompt),
            )
            return result
        except Exception as exc:
            telemetry.emit(
                "gemini.called", status="error",
                duration_ms=(_time.perf_counter() - started) * 1000,
                model=self.model_name, error=str(exc)[:200], fallback_used=fallback is not None,
            )
            if fallback is not None:
                return fallback
            raise
