from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from shared.config import settings
from shared.vectorstore import VectorStore

from ..agent.graph import graph
from ..ingestion.document_registry import DocumentRegistry
from ..ingestion.regulatory_parser import RegulatoryParser

router = APIRouter(prefix="/construction")

_store = VectorStore("construction", settings.chroma_persist_dir)
_registry = DocumentRegistry("./data/registry.json")


class QueryRequest(BaseModel):
    question: str
    mode: str = "auto"
    project_description: str | None = None


class QueryResponse(BaseModel):
    mode: str
    answer: str
    citations: list[str]
    conflicts: list[dict]
    gap_checklist: list[dict]
    confidence: float
    latency_ms: float


class IngestRequest(BaseModel):
    pdf_path: str
    doc_type: str  # "OSHA", "NFPA", or "IBC"


class IngestResponse(BaseModel):
    doc_id: str
    chunk_count: int


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    t0 = time.monotonic()
    initial_state = {
        "question": req.question,
        "mode": req.mode,
        "project_description": req.project_description,
        "_store": _store,
        "classified_mode": "",
        "extracted_section_ids": [],
        "answer": "",
        "citations": [],
        "conflicts": [],
        "gap_checklist": [],
        "confidence": 0.0,
        "latency_ms": 0.0,
    }
    result = graph.invoke(initial_state)
    latency_ms = round((time.monotonic() - t0) * 1000, 1)

    return QueryResponse(
        mode=result["classified_mode"],
        answer=result["answer"],
        citations=result["citations"],
        conflicts=result["conflicts"],
        gap_checklist=result["gap_checklist"],
        confidence=result["confidence"],
        latency_ms=latency_ms,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    pdf_path = Path(req.pdf_path)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.pdf_path}")

    if _registry.is_registered(str(pdf_path)):
        raise HTTPException(status_code=409, detail="Document already ingested.")

    parser = RegulatoryParser(
        doc_type=req.doc_type,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = parser.ingest(str(pdf_path), metadata={"doc_type": req.doc_type})
    _store.add_chunks(chunks)
    doc_id = _registry.register(req.doc_type, str(pdf_path), len(chunks))

    return IngestResponse(doc_id=doc_id, chunk_count=len(chunks))
