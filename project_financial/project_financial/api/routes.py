from __future__ import annotations

import asyncio
import json
import threading
import time
from queue import Queue

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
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


@router.post("/query/stream")
async def query_stream(req: QueryRequest):
    """NDJSON streaming endpoint — emits one JSON line per graph node."""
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

    def _produce(q: Queue) -> None:
        try:
            for event in graph.stream(initial_state):
                node, data = next(iter(event.items()))
                if node == "retrieve":
                    line = json.dumps({"event": "retrieved", "chunk_count": len(data.get("chunks", []))})
                elif node == "reason":
                    line = json.dumps({"event": "reasoning", "attempt": data.get("retry_count", 0)})
                elif node == "verify":
                    line = json.dumps({
                        "event": "verified",
                        "verified": len(data.get("numbers_verified", [])),
                        "unverified": len(data.get("unverified_numbers", [])),
                    })
                elif node == "format":
                    line = json.dumps({
                        "event": "done",
                        "answer": data.get("final_answer", ""),
                        "citations": data.get("citations", []),
                    })
                else:
                    continue
                q.put(line + "\n")
        finally:
            q.put(None)

    async def _astream():
        q: Queue = Queue()
        thread = threading.Thread(target=_produce, args=(q,), daemon=True)
        thread.start()
        loop = asyncio.get_event_loop()
        while True:
            line = await loop.run_in_executor(None, q.get)
            if line is None:
                break
            yield line

    return StreamingResponse(_astream(), media_type="application/x-ndjson")
