"""Structured logging with structlog.

Every log line is an event name plus key-value fields, for example:
    event="request_completed" method="POST" path="/chat" status_code=200 duration_ms=812.4
instead of free text. This makes logs searchable and easy to parse by log tools.

Request-scoped fields (request_id, and later user_id and session_id) are stored in
context variables. Once bound, they are added to every log line written while that
request is handled, including logs from agents and tools, without passing them around.
Context variables are per asyncio task, so concurrent requests never mix their fields.
"""

import logging
import sys

import structlog


def setup_logging(level: str = "INFO", log_format: str = "console") -> None:
    """Configure structlog and route standard-library logs (uvicorn, httpx) through it."""
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,  # adds request_id etc.
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]

    renderer: structlog.types.Processor
    if log_format == "json":
        renderer = structlog.processors.JSONRenderer()
        shared_processors.append(structlog.processors.format_exc_info)
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Format logs from other libraries (uvicorn, httpx, ...) the same way.
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)

    # Our middleware already logs each request, so uvicorn's access log would duplicate it.
    logging.getLogger("uvicorn.access").handlers = []
    logging.getLogger("uvicorn.access").propagate = False
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True

    # Client libraries log every HTTP call at INFO. Our own events already cover these calls.
    for name in ("httpx", "httpcore", "pinecone"):
        logging.getLogger(name).setLevel(max(logging.WARNING, root.level))


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structured logger. Use: log = get_logger(__name__)."""
    return structlog.stdlib.get_logger(name)
