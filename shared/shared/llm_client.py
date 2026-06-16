from __future__ import annotations

import time
from typing import TypeVar

import google.generativeai as genai
import instructor
import structlog
from pydantic import BaseModel

from .config import settings

logger = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)

_LLM_TIMEOUT = 60.0
_DEFAULT_MODEL = "gemini-2.0-flash"


class LLMClient:
    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self.model = model
        genai.configure(api_key=settings.gemini_api_key)

    def complete(self, system: str, user: str, response_model: type[T]) -> T:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                t0 = time.monotonic()
                genai_model = genai.GenerativeModel(
                    model_name=self.model,
                    system_instruction=system,
                )
                client = instructor.from_gemini(
                    client=genai_model,
                    mode=instructor.Mode.GEMINI_JSON,
                )
                result = client.chat.completions.create(
                    messages=[{"role": "user", "content": user}],
                    response_model=response_model,
                )
                latency_ms = round((time.monotonic() - t0) * 1000, 1)
                logger.info("llm_complete", model=self.model, latency_ms=latency_ms)
                return result
            except Exception as exc:
                msg = str(exc).lower()
                if ("quota" in msg or "rate" in msg or "resource exhausted" in msg):
                    if attempt == max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
                else:
                    raise
