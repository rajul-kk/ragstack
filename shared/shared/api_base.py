from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from collections import defaultdict

import chromadb
import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, make_asgi_app

from .config import settings
from .llm_client import _DEFAULT_MODEL


def _configure_structlog() -> None:
    _pretty = sys.stderr.isatty() or os.environ.get("LOG_FORMAT", "").lower() == "pretty"
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.dev.ConsoleRenderer() if _pretty else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


_configure_structlog()
logger = structlog.get_logger()

_HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["method", "path"],
)
_HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)


def create_app(title: str) -> FastAPI:
    app = FastAPI(title=title)

    app.mount("/metrics", make_asgi_app())

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    _UNPROTECTED = {"/health", "/metrics"}
    _ip_timestamps: dict[str, list[float]] = defaultdict(list)
    _RPM_WINDOW = 60.0

    if not settings.api_key:
        logger.warning("api_key_not_set", note="all endpoints publicly accessible — set API_KEY in production")

    def _client_ip(request: Request) -> str:
        if settings.trusted_proxy and request.client and request.client.host == settings.trusted_proxy:
            forwarded = request.headers.get("X-Forwarded-For", "")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        rpm = settings.rate_limit_rpm
        if rpm > 0 and request.url.path not in _UNPROTECTED:
            ip = _client_ip(request)
            now = time.monotonic()
            cutoff = now - _RPM_WINDOW
            _ip_timestamps[ip] = [t for t in _ip_timestamps[ip] if t > cutoff]
            if len(_ip_timestamps[ip]) >= rpm:
                return Response(
                    content='{"detail":"Rate limit exceeded"}',
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "60"},
                )
            _ip_timestamps[ip].append(now)
        return await call_next(request)

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if settings.api_key and request.url.path not in _UNPROTECTED:
            if request.headers.get("X-API-Key") != settings.api_key:
                return Response(content='{"detail":"Unauthorized"}', status_code=401, media_type="application/json")
        return await call_next(request)

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        t0 = time.monotonic()
        response = await call_next(request)
        if request.url.path != "/metrics":
            path = request.url.path
            _HTTP_LATENCY.labels(method=request.method, path=path).observe(time.monotonic() - t0)
            _HTTP_REQUESTS.labels(method=request.method, path=path, status=response.status_code).inc()
        return response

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
            "model": _DEFAULT_MODEL,
            "chroma_status": chroma_status,
        }

    return app
