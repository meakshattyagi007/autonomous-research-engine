"""
main.py

Application entry point for the Autonomous Multi-Agent Research Engine.

Bootstraps:
    - Structured JSON logging
    - FastAPI application with lifecycle management
    - API route registration
    - Graceful shutdown (LLM client connection pool cleanup)

Run locally::

    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Or with Docker::

    docker compose up
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.llm import shutdown_llm_client
from app.core.logger import configure_logging, get_logger

# Initialise logging FIRST — before any other imports that might log
configure_logging()
logger = get_logger(__name__)


# ── Lifecycle Manager ─────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan context manager for startup and shutdown events.

    Startup:
        - Log startup information
        - Validate required configuration
        - Warm up the LLM client connection pool

    Shutdown:
        - Close HTTP connection pools gracefully
    """
    settings = get_settings()

    logger.info(
        "research_engine_starting",
        environment=settings.app_env,
        port=settings.app_port,
        primary_model=settings.primary_model,
        fallback_model=settings.fallback_model,
        max_concurrent_tasks=settings.max_concurrent_research_tasks,
        max_revisions=settings.max_critic_revision_loops,
    )

    # Warm up: initialize the LLM client singleton (validates API key format)
    from app.core.llm import get_llm_client

    get_llm_client()
    logger.info("llm_client_initialized", model=settings.primary_model)

    yield  # Application runs here

    # ── Shutdown ───────────────────────────────────────────────────────────
    logger.info("research_engine_shutting_down")
    await shutdown_llm_client()
    logger.info("research_engine_stopped")


# ── Application Factory ────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        Configured ``FastAPI`` instance.
    """
    settings = get_settings()

    app = FastAPI(
        title="Autonomous Multi-Agent Research Engine",
        description=(
            "A production-grade AI research system where specialised agents "
            "(Planner, Researcher, Writer, Critic) collaborate autonomously "
            "to generate high-quality, citation-backed research reports."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ───────────────────────────────────────────────────────────────
    origins = [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8502",
        "http://127.0.0.1:8502",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ] if not settings.is_production else [
        # In production, restrict to known frontend origins
        "https://your-frontend.com",
    ]
    
    allow_all_origins = "*" in origins
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request/Response Logging Middleware ────────────────────────────────
    @app.middleware("http")
    async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Log every HTTP request with method, path, and response status."""
        import time

        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000

        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=round(elapsed, 2),
        )
        return response

    # ── Global Exception Handler ───────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_api_exception",
            path=request.url.path,
            method=request.method,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An internal server error occurred.",
                "type": type(exc).__name__,
            },
        )

    # ── Routes ─────────────────────────────────────────────────────────────
    app.include_router(router, prefix="", tags=["Research Engine"])

    return app


# ── Application Instance ───────────────────────────────────────────────────────

app = create_app()


# ── Dev Runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_config=None,  # Use our structlog config instead of uvicorn's
        access_log=False,  # Handled by our middleware
    )
