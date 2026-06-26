from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from shared.source_tracer import SourceTracer
from shared.vectorstore import VectorStore

from .nodes import format_node, reason_node, retrieve_node, verify_node


class FinancialState(TypedDict):
    # Inputs
    ticker: str
    year: int
    question: str
    # Injected dependencies (not serialised)
    _store: VectorStore
    _tracer: SourceTracer
    # Working state
    chunks: list
    draft_answer: str
    reasoning_steps: list
    retry_count: int
    numbers_verified: list
    unverified_numbers: list
    # Output
    final_answer: str
    citations: list


def _should_retry(state: FinancialState) -> str:
    if state.get("unverified_numbers") and state.get("retry_count", 0) < 2:
        return "reason"
    return "format"


def build_graph() -> Any:
    g = StateGraph(FinancialState)

    g.add_node("retrieve", retrieve_node)  # type: ignore[type-var]
    g.add_node("reason",   reason_node)    # type: ignore[type-var]
    g.add_node("verify",   verify_node)    # type: ignore[type-var]
    g.add_node("format",   format_node)    # type: ignore[type-var]

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "reason")
    g.add_edge("reason",   "verify")
    g.add_conditional_edges("verify", _should_retry, {"reason": "reason", "format": "format"})
    g.add_edge("format", END)

    return g.compile()


# Module-level compiled graph — import and call .invoke()
graph = build_graph()
