from __future__ import annotations

import uuid

import chromadb
import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .config import settings

logger = structlog.get_logger()


def create_app(title: str) -> FastAPI:
    app = FastAPI(title=title)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
            )
        return response

    @app.get("/health")
    def health():
        try:
            client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
            client.heartbeat()
            chroma_status = "ok"
        except Exception:
            chroma_status = "error"

        return {
            "status": "ok" if chroma_status == "ok" else "degraded",
            "model": "claude-sonnet-4-6",
            "chroma_dir": settings.chroma_persist_dir,
            "chroma_status": chroma_status,
        }

    return app
