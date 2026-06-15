from __future__ import annotations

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
    async def log_requests(request: Request, call_next):
        response = await call_next(request)
        logger.info("request", method=request.method, path=request.url.path,
                    status=response.status_code)
        return response

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": "claude-sonnet-4-6",
            "chroma_dir": settings.chroma_persist_dir,
        }

    return app
