"""Request middleware: gives every request an ID and logs it.

For each HTTP request this middleware:
1. Takes the caller's X-Request-ID header if it is safe, or creates a new ID.
2. Binds the ID to the logging context, so every log line for this request carries it.
3. Logs one "request_completed" line with method, path, status and duration.
4. Returns the ID in the X-Request-ID response header, so the frontend can show it
   and support can find the matching logs and traces.
"""

import re
import time
import uuid

import structlog
from fastapi import FastAPI, Request, Response
from starlette.middleware.base import RequestResponseEndpoint

from app.core.exceptions import unhandled_error_handler
from app.core.logging import get_logger

log = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# Accept only short IDs made of safe characters, so callers cannot inject text into logs.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_request_id(request: Request) -> str:
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    return incoming if _SAFE_REQUEST_ID.match(incoming) else uuid.uuid4().hex


async def request_context_middleware(request: Request, call_next: RequestResponseEndpoint) -> Response:
    request_id = _resolve_request_id(request)

    # Start each request with a clean logging context, then add this request's ID.
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)

    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:  # anything the route-level handlers did not catch
        response = await unhandled_error_handler(request, exc)

    duration_ms = round((time.perf_counter() - started) * 1000, 1)
    response.headers[REQUEST_ID_HEADER] = request_id
    log.info(
        "request_completed",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=duration_ms,
    )
    return response


def register_middleware(app: FastAPI) -> None:
    app.middleware("http")(request_context_middleware)
