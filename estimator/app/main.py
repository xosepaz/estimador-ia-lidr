import structlog
from contextlib import asynccontextmanager

import logfire
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db.session import get_engine
from app.embedding_pipeline.router import router as embeddings_router
from app.generation.graph.checkpointer import close_checkpointer
from app.routers import estimations, graph_estimation, sessions, supervisor_estimation


def configure_logging() -> None:
    """Set up structlog: JSON in production, human-readable in development."""
    settings = get_settings()

    if settings.APP_ENV == "production":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


_observability_configured = False


def configure_observability(app: FastAPI) -> None:
    """Session 13: Logfire instrumentation, one span per graph node.

    Works with or without a real Logfire account — `send_to_logfire`
    defaults to shipping only when LOGFIRE_TOKEN is set, and spans always
    also render to the console either way, so `uv run uvicorn ...` alone
    already produces a real, inspectable trace.

    Guarded to run once per process: the test suite creates many
    short-lived `TestClient(app)` instances against this same module-level
    `app`, each re-running the lifespan — `instrument_fastapi` raises if the
    same app object is instrumented twice.
    """
    global _observability_configured
    if _observability_configured:
        return
    _observability_configured = True

    settings = get_settings()
    logfire.configure(
        token=settings.LOGFIRE_TOKEN,
        send_to_logfire="if-token-present",
        service_name="estimator",
        environment=settings.APP_ENV,
        inspect_arguments=False,
    )
    logfire.instrument_fastapi(app)
    logfire.instrument_asyncpg()
    logfire.instrument_httpx()  # captures the OpenAI Responses API calls (SDK uses httpx)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    configure_logging()
    configure_observability(app)
    log = structlog.get_logger()
    settings = get_settings()
    log.info("application_started", environment=settings.APP_ENV)

    # The Session 13 graph's checkpointer connects lazily on first use (see
    # app.routers.graph_estimation), not here: psycopg's async driver
    # requires a selector event loop, which isn't available on Windows'
    # default ProactorEventLoop — connecting unconditionally at startup
    # would break every test that spins up this app via TestClient on
    # Windows, most of which never touch the graph endpoint at all.
    yield

    await close_checkpointer()
    await get_engine().dispose()
    log.info("application_shutdown")


app = FastAPI(
    title="Software Estimation Service",
    description="AI-powered software estimation service with typed input and versioned prompts",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(estimations.router)
app.include_router(sessions.router)
app.include_router(embeddings_router)
app.include_router(graph_estimation.router)
app.include_router(supervisor_estimation.router)


@app.get("/health")
async def health_check() -> dict:
    """Return service health status."""
    settings = get_settings()
    return {
        "status": "healthy",
        "version": "0.1.0",
        "environment": settings.APP_ENV,
    }
