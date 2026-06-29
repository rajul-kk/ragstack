from __future__ import annotations

import functools

import structlog
from pydantic import BaseModel
from shared.ingestion import Chunk
from shared.llm_client import LLMClient
from shared.reranker import Reranker
from shared.vectorstore import VectorStore

from .prompts import QA_SYSTEM, QA_USER, ROUTER_SYSTEM
from .tools import GapItem, analyse_gaps, detect_conflict

logger = structlog.get_logger()
_llm = LLMClient()
_reranker = Reranker()
_reranker.warm()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class _RouterResult(BaseModel):
    mode: str
    section_ids: list[str]
    project_description: str | None


@functools.lru_cache(maxsize=512)
def classify_question(question: str) -> tuple[str, list[str], str | None]:
    result = _llm.complete(
        system=ROUTER_SYSTEM,
        user=question,
        response_model=_RouterResult,
    )
    mode = result.mode if result.mode in ("qa", "conflict", "gap") else "qa"
    return mode, result.section_ids, result.project_description


def router_node(state: dict) -> dict:
    try:
        mode, section_ids, project_desc = classify_question(state["question"])
        effective_mode = state.get("mode", "auto")
        if effective_mode != "auto":
            mode = effective_mode
        return {
            "classified_mode": mode,
            "extracted_section_ids": section_ids,
            "project_description": project_desc or state.get("project_description"),
        }
    except Exception as exc:
        logger.error("router_node_failed", error=str(exc))
        fallback_mode = state.get("mode", "qa") if state.get("mode") != "auto" else "qa"
        return {
            "classified_mode": fallback_mode,
            "extracted_section_ids": [],
            "project_description": state.get("project_description"),
        }


# ---------------------------------------------------------------------------
# QA branch
# ---------------------------------------------------------------------------

def qa_node(state: dict) -> dict:
    try:
        store: VectorStore = state["_store"]
        results = store.query(state["question"], top_k=20)
        results = _reranker.rerank(state["question"], results, top_k=10)
        chunks = [r.chunk for r in results]

        chunks_text = "\n\n".join(
            f'<source_chunk id="{c.metadata.get("doc_type", "DOC")}:{c.section_id}:p.{c.page}">\n{c.text}\n</source_chunk>'
            for c in chunks
        )

        class _Answer(BaseModel):
            answer: str
            citations: list[str]

        result = _llm.complete(
            system=QA_SYSTEM,
            user=QA_USER.format(question=state["question"], chunks=chunks_text),
            response_model=_Answer,
        )
        return {
            "answer": result.answer,
            "citations": result.citations,
            "conflicts": [],
            "gap_checklist": [],
            "confidence": 0.9,
        }
    except Exception as exc:
        logger.error("qa_node_failed", error=str(exc))
        return {
            "answer": "Error: QA step failed.",
            "citations": [],
            "conflicts": [],
            "gap_checklist": [],
            "confidence": 0.0,
        }


# ---------------------------------------------------------------------------
# Conflict branch
# ---------------------------------------------------------------------------

def conflict_node(state: dict) -> dict:
    try:
        store: VectorStore = state["_store"]
        section_ids: list[str] = state.get("extracted_section_ids", [])

        all_chunks: list[Chunk] = []
        for sid in section_ids[:2]:
            results = store.query(sid, top_k=3, filters=None)
            all_chunks.extend(r.chunk for r in results)

        if len(all_chunks) < 2:
            return {
                "answer": "Could not retrieve both sections for conflict analysis.",
                "citations": [],
                "conflicts": [],
                "gap_checklist": [],
                "confidence": 0.0,
            }

        conflict_result = detect_conflict(all_chunks[0], all_chunks[1])
        citations = [
            f"[{all_chunks[0].metadata.get('doc_type', 'DOC')}:{all_chunks[0].section_id}]",
            f"[{all_chunks[1].metadata.get('doc_type', 'DOC')}:{all_chunks[1].section_id}]",
        ]

        answer = (
            conflict_result["description"]
            if conflict_result["conflict_found"]
            else "No conflict found between the specified sections."
        )

        return {
            "answer": answer,
            "citations": citations,
            "conflicts": [conflict_result],
            "gap_checklist": [],
            "confidence": conflict_result["confidence"],
        }
    except Exception as exc:
        logger.error("conflict_node_failed", error=str(exc))
        return {
            "answer": "Error: conflict analysis failed.",
            "citations": [],
            "conflicts": [],
            "gap_checklist": [],
            "confidence": 0.0,
        }


# ---------------------------------------------------------------------------
# Gap branch
# ---------------------------------------------------------------------------

def gap_node(state: dict) -> dict:
    try:
        store: VectorStore = state["_store"]
        project_desc: str = state.get("project_description") or state["question"]

        results = store.query(project_desc, top_k=30)
        results = _reranker.rerank(project_desc, results, top_k=15)
        chunks = [r.chunk for r in results]

        gap_items: list[GapItem] = analyse_gaps(project_desc, chunks)

        citations = list({item.source for item in gap_items})
        gap_checklist = [
            {
                "requirement": item.requirement,
                "source": item.source,
                "addressed": item.addressed,
                "gap_description": item.gap_description,
                "severity": item.severity,
            }
            for item in gap_items
        ]

        return {
            "answer": f"Gap analysis complete. Found {sum(1 for g in gap_items if not g.addressed)} unaddressed requirements.",
            "citations": citations,
            "conflicts": [],
            "gap_checklist": gap_checklist,
            "confidence": 0.85,
        }
    except Exception as exc:
        logger.error("gap_node_failed", error=str(exc))
        return {
            "answer": "Error: gap analysis failed.",
            "citations": [],
            "conflicts": [],
            "gap_checklist": [],
            "confidence": 0.0,
        }


def format_node(state: dict) -> dict:
    return {}
