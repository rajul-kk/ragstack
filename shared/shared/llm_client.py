from __future__ import annotations

import time
from typing import TypeVar

import anthropic
import instructor
import structlog
from pydantic import BaseModel

logger = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)

_LLM_TIMEOUT = 60.0  # seconds per request


class LLMClient:
    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._raw = anthropic.Anthropic(timeout=_LLM_TIMEOUT)
        self._client = instructor.from_anthropic(self._raw)

    def complete(self, system: str, user: str, response_model: type[T]) -> T:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                t0 = time.monotonic()
                result, completion = self._client.messages.create_with_completion(
                    model=self.model,
                    max_tokens=4096,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    response_model=response_model,
                )
                latency_ms = round((time.monotonic() - t0) * 1000, 1)
                logger.info(
                    "llm_complete",
                    model=self.model,
                    latency_ms=latency_ms,
                    tokens_in=completion.usage.input_tokens,
                    tokens_out=completion.usage.output_tokens,
                )
                return result  # type: ignore[return-value]
            except anthropic.RateLimitError:
                if attempt == max_retries - 1:
                    raise
                time.sleep(2**attempt)
