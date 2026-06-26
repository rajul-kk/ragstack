from __future__ import annotations

import time
from typing import TypeVar

import structlog
from google import genai
from google.genai import types
from prometheus_client import Counter, Histogram
from pydantic import BaseModel

from .config import settings

logger = structlog.get_logger()

_LLM_LATENCY = Histogram(
    "llm_call_duration_seconds",
    "LLM generate_content latency",
    ["model"],
)
_LLM_ERRORS = Counter(
    "llm_call_errors_total",
    "LLM call errors",
    ["model", "error_type"],
)

T = TypeVar("T", bound=BaseModel)

_DEFAULT_MODEL = "gemma-4-26b-it"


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
                latency_s = time.monotonic() - t0
                _LLM_LATENCY.labels(model=self.model).observe(latency_s)
                logger.info("llm_complete", model=self.model, latency_ms=round(latency_s * 1000, 1))
                return response_model.model_validate_json(response.text or "")
            except Exception as exc:
                msg = str(exc).lower()
                if "quota" in msg or "rate" in msg or "resource exhausted" in msg:
                    _LLM_ERRORS.labels(model=self.model, error_type="rate_limit").inc()
                    if attempt == max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
                else:
                    _LLM_ERRORS.labels(model=self.model, error_type="error").inc()
                    raise
        raise RuntimeError("LLM retries exhausted")
