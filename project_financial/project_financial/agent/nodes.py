from __future__ import annotations

import re

import anthropic
import structlog
from pydantic import BaseModel

from shared.ingestion import Chunk
from shared.llm_client import LLMClient
from shared.source_tracer import SourceTracer
from shared.vectorstore import VectorStore

from .prompts import FORMAT_SYSTEM, REASON_SYSTEM, REASON_USER, RETRY_NOTE_TEMPLATE
from .tools import CALCULATOR_TOOL_SCHEMA, run_calculator

logger = structlog.get_logger()

# 120s timeout for the tool-use loop (longer than LLMClient default — multi-turn)
_raw_client = anthropic.Anthropic(timeout=120.0)
_llm = LLMClient()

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
        bare = m.replace(",", "").split(".")[0]  # integer part only for length/year check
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
        parts.append(f"[{c.section_id}:p.{c.page}] {c.text}")
    return "\n\n".join(parts)


def _run_reason_with_tools(
    question: str,
    chunks: list[Chunk],
    retry_note: str = "",
) -> str:
    """Call Anthropic with calculator tool; loop until model stops calling tools."""
    messages = [
        {
            "role": "user",
            "content": REASON_USER.format(
                question=question,
                chunks=_chunks_to_str(chunks),
                retry_note=retry_note,
            ),
        }
    ]

    for _ in range(10):  # max tool-call iterations
        response = _raw_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=REASON_SYSTEM,
            tools=[CALCULATOR_TOOL_SCHEMA],
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            text_blocks = [b.text for b in response.content if hasattr(b, "text")]
            return "\n".join(text_blocks)

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use" and block.name == "calculator":
                    try:
                        value = run_calculator(block.input["expression"])
                        result_str = str(value)
                    except ValueError as e:
                        result_str = f"Error: {e}"
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                    })

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

    return "Error: max tool iterations reached."


# ---------------------------------------------------------------------------
# LangGraph node functions — each takes state dict, returns partial update
# ---------------------------------------------------------------------------

def retrieve_node(state: dict) -> dict:
    try:
        store: VectorStore = state["_store"]
        filters = {"ticker": state["ticker"], "year": str(state["year"])}
        results = store.query(state["question"], top_k=10, filters=filters)
        return {"chunks": [r.chunk for r in results]}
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
