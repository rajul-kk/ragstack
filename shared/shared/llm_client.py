from __future__ import annotations

import time
from typing import TypeVar

import structlog
from google import genai
from google.genai import types
from pydantic import BaseModel

from .config import settings

logger = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)

_DEFAULT_MODEL = "gemini-2.0-flash"


class LLMClient:
    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self.model = model
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def complete(self, system: str, user: str, response_model: type[T]) -> T:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                t0 = time.monotonic()
                response = self._get_client().models.generate_content(
                    model=self.model,
                    contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        response_mime_type="application/json",
                        response_schema=response_model,
                    ),
                )
                latency_ms = round((time.monotonic() - t0) * 1000, 1)
                logger.info("llm_complete", model=self.model, latency_ms=latency_ms)
                return response_model.model_validate_json(response.text)
            except Exception as exc:
                msg = str(exc).lower()
                if "quota" in msg or "rate" in msg or "resource exhausted" in msg:
                    if attempt == max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
                else:
                    raise
