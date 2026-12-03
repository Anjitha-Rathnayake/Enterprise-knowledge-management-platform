"""FastAPI application entry point.

Run locally:
    uvicorn app.main:app --reload

create_app() builds the app in one place (the "app factory" pattern). Tests call it to get
a fresh app, and later steps add their routers and startup work here.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import health
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.core.middleware import register_middleware
from app.observability.tracing import configure_tracing

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup and shutdown work. Later steps open and close clients here (Pinecone, MCP)."""
    settings = get_settings()
    log.info("app_starting", app=settings.app_name, version=settings.app_version, environment=settings.app_env)

    missing = settings.missing_secrets()
    if missing:
        # Start anyway, so the API can report the problem on /health/ready.
        log.warning("missing_configuration", missing=missing)
    if settings.jwt_secret.get_secret_value() == "change-me":
        log.warning("insecure_jwt_secret", hint="Set JWT_SECRET in .env")

    yield
    log.info("app_stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(level=settings.log_level, log_format=settings.log_format)
    configure_tracing(settings)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="AI assistant that answers questions from the bank's internal knowledge base.",
        lifespan=lifespan,
    )
    register_middleware(app)
    register_exception_handlers(app)
    app.include_router(health.router)
    return app


app = create_app()
