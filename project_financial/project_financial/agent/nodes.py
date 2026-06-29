from __future__ import annotations

import re

import structlog
from google import genai
from google.genai import types
from pydantic import BaseModel
from shared.config import settings
from shared.ingestion import Chunk
from shared.llm_client import _DEFAULT_MODEL, LLMClient
from shared.reranker import Reranker
from shared.source_tracer import SourceTracer
from shared.vectorstore import VectorStore

from .prompts import FORMAT_SYSTEM, REASON_SYSTEM, REASON_USER, RETRY_NOTE_TEMPLATE
from .tools import run_calculator

logger = structlog.get_logger()

_llm = LLMClient()
_reranker = Reranker()
_reranker.warm()

_NUMBER_RE = re.compile(r"\$?([\d,]+\.?\d*)")
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")


def _extract_numbers_from_text(text: str) -> list[str]:
    """Return financial numeric strings from text.

    Skips years (1900-2099) and numbers with fewer than 3 digits — these are
    overwhelmingly page numbers, footnote indices, and section references that
    would produce false unverified flags during verify_node.
    """
    matches = _NUMBER_RE.findall(text)
    result = []
    for m in matches:
        bare = m.replace(",", "").split(".")[0]
        if _YEAR_RE.match(bare) or len(bare) <= 2:
            continue
        result.append(m)
        result.append(m.replace(",", ""))
    return list(set(result))


def _check_number_in_chunks(number: str, chunks: list[Chunk]) -> bool:
    normalised = number.replace(",", "")
    for chunk in chunks:
        if normalised in chunk.text.replace(",", ""):
            return True
    return False


def _chunks_to_str(chunks: list[Chunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(
            f'<source_chunk id="{c.section_id}:p.{c.page}">\n{c.text}\n</source_chunk>'
        )
    return "\n\n".join(parts)


def _calculator_tool(expression: str) -> str:
    """Evaluate an arithmetic expression. MUST be used for every numerical calculation."""
    try:
        return str(run_calculator(expression))
    except ValueError as exc:
        return f"Error: {exc}"


def _run_reason_with_tools(
    question: str,
    chunks: list[Chunk],
    retry_note: str = "",
) -> str:
    """Call Gemini with calculator tool via automatic function calling."""
    client = genai.Client(api_key=settings.gemini_api_key)
    user_content = REASON_USER.format(
        question=question,
        chunks=_chunks_to_str(chunks),
        retry_note=retry_note,
    )
    response = client.models.generate_content(
        model=_DEFAULT_MODEL,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=REASON_SYSTEM,
            tools=[_calculator_tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=False,
                maximum_remote_calls=10,
            ),
        ),
    )
    return response.text or ""


# ---------------------------------------------------------------------------
# LangGraph node functions — each takes state dict, returns partial update
# ---------------------------------------------------------------------------

def retrieve_node(state: dict) -> dict:
    try:
        store: VectorStore = state["_store"]
        filters = {"ticker": state["ticker"], "year": str(state["year"])}
        results = store.query(state["question"], top_k=20, filters=filters)
        reranked = _reranker.rerank(state["question"], results, top_k=10)
        return {"chunks": [r.chunk for r in reranked]}
    except Exception as exc:
        logger.error("retrieve_node_failed", error=str(exc))
        return {"chunks": []}


def reason_node(state: dict) -> dict:
    try:
        retry_note = ""
        if state.get("unverified_numbers"):
            retry_note = RETRY_NOTE_TEMPLATE.format(
                unverified=", ".join(state["unverified_numbers"])
            )

        draft = _run_reason_with_tools(
            question=state["question"],
            chunks=state["chunks"],
            retry_note=retry_note,
        )

        steps = state.get("reasoning_steps", [])
        steps.append(draft)

        return {
            "draft_answer": draft,
            "reasoning_steps": steps,
            "retry_count": state.get("retry_count", 0),
        }
    except Exception as exc:
        logger.error("reason_node_failed", error=str(exc))
        return {
            "draft_answer": "Error: reasoning step failed.",
            "reasoning_steps": state.get("reasoning_steps", []),
            "retry_count": state.get("retry_count", 0),
        }


def verify_node(state: dict) -> dict:
    try:
        tracer: SourceTracer = state["_tracer"]
        chunks: list[Chunk] = state["chunks"]
        draft: str = state["draft_answer"]

        numbers = _extract_numbers_from_text(draft)
        verified = []
        unverified = []

        for num in numbers:
            if _check_number_in_chunks(num, chunks):
                cid = tracer.record(num, chunks)
                verified.append(cid)
            else:
                unverified.append(num)

        return {
            "numbers_verified": verified,
            "unverified_numbers": unverified,
            "retry_count": state.get("retry_count", 0) + 1,
        }
    except Exception as exc:
        logger.error("verify_node_failed", error=str(exc))
        return {
            "numbers_verified": [],
            "unverified_numbers": [],
            "retry_count": state.get("retry_count", 0) + 1,
        }


class FinancialAnswer(BaseModel):
    answer: str
    citations: list[str]
    numbers_verified: list[str]
    unverified_numbers: list[str]


def format_node(state: dict) -> dict:
    try:
        class _Output(BaseModel):
            answer: str
            citations: list[str]

        result = _llm.complete(
            system=FORMAT_SYSTEM,
            user=f"Draft answer:\n{state['draft_answer']}",
            response_model=_Output,
        )

        return {
            "final_answer": result.answer,
            "citations": result.citations,
        }
    except Exception as exc:
        logger.error("format_node_failed", error=str(exc))
        return {
            "final_answer": state.get("draft_answer", "Error: formatting failed."),
            "citations": [],
        }
