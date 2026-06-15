from __future__ import annotations

import json
import re

import anthropic
from pydantic import BaseModel

from shared.ingestion import Chunk
from shared.llm_client import LLMClient
from shared.source_tracer import SourceTracer
from shared.vectorstore import VectorStore

from .prompts import FORMAT_SYSTEM, REASON_SYSTEM, REASON_USER, RETRY_NOTE_TEMPLATE
from .tools import CALCULATOR_TOOL_SCHEMA, run_calculator

_raw_client = anthropic.Anthropic()
_llm = LLMClient()

_NUMBER_RE = re.compile(r"\$?([\d,]+\.?\d*)")


def _extract_numbers_from_text(text: str) -> list[str]:
    """Return all numeric strings found in text, both raw and comma-formatted."""
    matches = _NUMBER_RE.findall(text)
    result = []
    for m in matches:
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
            # Extract text from final response
            text_blocks = [b.text for b in response.content if hasattr(b, "text")]
            return "\n".join(text_blocks)

        if response.stop_reason == "tool_use":
            # Execute each tool call and append results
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
    store: VectorStore = state["_store"]
    filters = {"ticker": state["ticker"], "year": str(state["year"])}
    results = store.query(state["question"], top_k=10, filters=filters)
    return {"chunks": [r.chunk for r in results]}


def reason_node(state: dict) -> dict:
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


def verify_node(state: dict) -> dict:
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


class FinancialAnswer(BaseModel):
    answer: str
    citations: list[str]
    numbers_verified: list[str]
    unverified_numbers: list[str]


def format_node(state: dict) -> dict:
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
