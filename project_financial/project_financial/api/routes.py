from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from shared.config import settings
from shared.source_tracer import SourceTracer
from shared.vectorstore import VectorStore

from ..agent.graph import graph
from ..ingestion.edgar import download_10k
from ..ingestion.financial_parser import FinancialParser

router = APIRouter(prefix="/financial")

_store = VectorStore("financial", settings.chroma_persist_dir)
_tracer = SourceTracer()
_parser = FinancialParser(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
)


class QueryRequest(BaseModel):
    ticker: str
    year: int
    question: str


class QueryResponse(BaseModel):
    answer: str
    reasoning_steps: list[str]
    citations: list[str]
    numbers_verified: list[str]
    unverified_numbers: list[str]
    latency_ms: float


class IngestRequest(BaseModel):
    ticker: str
    year: int


class IngestResponse(BaseModel):
    chunk_count: int


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    t0 = time.monotonic()
    initial_state = {
        "ticker": req.ticker,
        "year": req.year,
        "question": req.question,
        "_store": _store,
        "_tracer": _tracer,
        "chunks": [],
        "draft_answer": "",
        "reasoning_steps": [],
        "retry_count": 0,
        "numbers_verified": [],
        "unverified_numbers": [],
        "final_answer": "",
        "citations": [],
    }
    result = graph.invoke(initial_state)
    latency_ms = round((time.monotonic() - t0) * 1000, 1)

    return QueryResponse(
        answer=result["final_answer"],
        reasoning_steps=result["reasoning_steps"],
        citations=result["citations"],
        numbers_verified=result["numbers_verified"],
        unverified_numbers=result["unverified_numbers"],
        latency_ms=latency_ms,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest):
    try:
        pdf_paths = await asyncio.to_thread(download_10k, req.ticker, req.year)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    total_chunks = 0
    for pdf_path in pdf_paths:
        chunks = await asyncio.to_thread(
            _parser.ingest,
            str(pdf_path),
            {"ticker": req.ticker, "year": str(req.year)},
        )
        _store.add_chunks(chunks)
        total_chunks += len(chunks)
    return IngestResponse(chunk_count=total_chunks)
