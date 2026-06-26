from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from shared.vectorstore import VectorStore

from .nodes import conflict_node, gap_node, qa_node, router_node


class ConstructionState(TypedDict):
    # Inputs
    question: str
    mode: str          # "auto", "qa", "conflict", "gap"
    project_description: str | None
    # Injected dependency
    _store: VectorStore
    # Working state
    classified_mode: str
    extracted_section_ids: list
    # Output
    answer: str
    citations: list
    conflicts: list
    gap_checklist: list
    confidence: float
    latency_ms: float


def _route(state: ConstructionState) -> str:
    return state["classified_mode"]


def build_graph() -> Any:
    g = StateGraph(ConstructionState)

    g.add_node("router",   router_node)    # type: ignore[type-var]
    g.add_node("qa",       qa_node)        # type: ignore[type-var]
    g.add_node("conflict", conflict_node)  # type: ignore[type-var]
    g.add_node("gap",      gap_node)       # type: ignore[type-var]

    g.set_entry_point("router")
    g.add_conditional_edges(
        "router",
        _route,
        {"qa": "qa", "conflict": "conflict", "gap": "gap"},
    )
    g.add_edge("qa",       END)
    g.add_edge("conflict", END)
    g.add_edge("gap",      END)

    return g.compile()


graph = build_graph()
