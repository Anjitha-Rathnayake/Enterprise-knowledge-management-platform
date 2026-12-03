"""FastAPI application entry point.

Run locally:
    uvicorn app.main:app --reload

create_app() builds the app in one place (the "app factory" pattern). Tests call it to get
a fresh app, and later steps add their routers and startup work here.
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from app.agents.graph import build_graph, checkpoint_serializer, open_agent_dependencies
from app.api.routes import admin, auth, chat, health, memory
from app.core.config import get_settings
from app.core.exceptions import AppError, register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.core.middleware import register_middleware
from app.memory.short_term import open_memory_backends
from app.observability.tracing import configure_tracing

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: build the agent graph once. Shutdown: close connections (Pinecone)."""
    settings = get_settings()
    log.info("app_starting", app=settings.app_name, version=settings.app_version, environment=settings.app_env)

    missing = settings.missing_secrets()
    if missing:
        log.warning("missing_configuration", missing=missing)
    if settings.jwt_secret.get_secret_value() == "change-me":
        log.warning("insecure_jwt_secret", hint="Set JWT_SECRET in .env")

    async with AsyncExitStack() as resources:
        app.state.agent_graph = None
        app.state.memory_persistent = False
        try:
            deps = await resources.enter_async_context(open_agent_dependencies(settings))
            backends = await resources.enter_async_context(open_memory_backends(settings, checkpoint_serializer()))
            app.state.memory_persistent = backends.persistent
            app.state.agent_graph = build_graph(deps, checkpointer=backends.checkpointer, store=backends.store)
            log.info("agents_ready", persistent_memory=backends.persistent)
        except AppError as exc:
            # Start anyway: health checks still work and chat answers 503 with a clear message.
            log.error("agents_unavailable", reason=exc.message, **exc.details)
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
    app.state.rate_limiters = {}  # token buckets, see app/core/rate_limit.py
    register_middleware(app)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(memory.router)
    app.include_router(admin.router)
    return app


app = create_app()
