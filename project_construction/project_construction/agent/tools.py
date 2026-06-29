from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel
from shared.ingestion import Chunk
from shared.llm_client import LLMClient

from .prompts import CONFLICT_SYSTEM, CONFLICT_USER, GAP_SYSTEM, GAP_USER

_llm = LLMClient()


@dataclass
class GapItem:
    requirement: str
    source: str
    addressed: bool
    gap_description: str
    severity: Literal["critical", "major", "minor"]


# ---------------------------------------------------------------------------
# conflict_detector_tool
# ---------------------------------------------------------------------------

class _ConflictResult(BaseModel):
    conflict_found: bool
    description: str
    precedence_rule: str
    confidence: float


def detect_conflict(chunk_a: Chunk, chunk_b: Chunk) -> dict:
    result = _llm.complete(
        system=CONFLICT_SYSTEM,
        user=CONFLICT_USER.format(
            section_a_id=chunk_a.section_id,
            text_a=chunk_a.text,
            section_b_id=chunk_b.section_id,
            text_b=chunk_b.text,
        ),
        response_model=_ConflictResult,
    )
    return {
        "conflict_found": result.conflict_found,
        "description": result.description,
        "precedence_rule": result.precedence_rule,
        "confidence": result.confidence,
    }


# ---------------------------------------------------------------------------
# gap_analyser_tool
# ---------------------------------------------------------------------------

class _GapItemModel(BaseModel):
    requirement: str
    source: str
    addressed: bool
    gap_description: str
    severity: Literal["critical", "major", "minor"]


class _GapAnalysisResult(BaseModel):
    gaps: list[_GapItemModel]


def analyse_gaps(project_description: str, chunks: list[Chunk]) -> list[GapItem]:
    chunks_text = "\n\n".join(
        f'<source_chunk id="{c.metadata.get("doc_type", "DOC")}:{c.section_id}">\n{c.text}\n</source_chunk>'
        for c in chunks
    )
    result = _llm.complete(
        system=GAP_SYSTEM,
        user=GAP_USER.format(
            project_description=project_description,
            chunks=chunks_text,
        ),
        response_model=_GapAnalysisResult,
    )
    return [
        GapItem(
            requirement=g.requirement,
            source=g.source,
            addressed=g.addressed,
            gap_description=g.gap_description,
            severity=g.severity,
        )
        for g in result.gaps
    ]
