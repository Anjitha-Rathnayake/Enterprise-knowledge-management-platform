"""Application exceptions and the FastAPI handlers that turn them into JSON errors.

Design:
- One base class, AppError. Each subclass fixes its HTTP status and a stable error code
  (e.g. "LLM_UNAVAILABLE"), so the frontend can react to the code, not the message text.
- Messages in AppError are written for users and are safe to show. Internal details
  (stack traces, provider error text) go to the logs only, never to the response.
  This avoids leaking internals, which is also a security control.
- Every error response has the same shape and includes the request_id, so a user's
  error report can be matched to the exact log lines and LangSmith trace.

Error response shape:
    {"error": {"code": "LLM_UNAVAILABLE", "message": "...", "request_id": "..."}}
"""

from typing import Any

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger

log = get_logger(__name__)


class AppError(Exception):
    """Base class for expected application errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "INTERNAL_ERROR"
    default_message: str = "Something went wrong. Please try again."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.message = message or self.default_message
        self.details = details or {}  # extra info for the logs, not sent to the user
        self.headers = headers  # extra response headers, e.g. Retry-After
        super().__init__(self.message)


# --- Client errors (the request is the problem) ---


class InvalidRequestError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "INVALID_REQUEST"
    default_message = "The request is not valid."


class AuthenticationError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "NOT_AUTHENTICATED"
    default_message = "Please sign in to continue."

    def __init__(self, message: str | None = None, *, details: dict[str, Any] | None = None):
        # The standard header telling clients which kind of login is expected.
        super().__init__(message, details=details, headers={"WWW-Authenticate": "Bearer"})


class AuthorizationError(AppError):
    status_code = status.HTTP_403_FORBIDDEN
    error_code = "NOT_AUTHORIZED"
    default_message = "Your role does not have access to this action."


class RateLimitExceededError(AppError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    error_code = "RATE_LIMITED"
    default_message = "Too many requests. Please wait a moment and try again."

    def __init__(self, retry_after_seconds: int, message: str | None = None, *, details: dict[str, Any] | None = None):
        self.retry_after_seconds = retry_after_seconds
        message = message or f"Too many requests. Please wait {retry_after_seconds} seconds and try again."
        # Retry-After is the standard header telling clients how long to wait.
        super().__init__(message, details=details, headers={"Retry-After": str(retry_after_seconds)})


# --- Dependency errors (a service we rely on failed) ---


class LLMServiceError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "LLM_UNAVAILABLE"
    default_message = "The language model is temporarily unavailable. Please try again shortly."


class VectorStoreError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "SEARCH_UNAVAILABLE"
    default_message = "Document search is temporarily unavailable."


class MCPServiceError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "MCP_UNAVAILABLE"
    default_message = "The enterprise data service is temporarily unavailable."


class AssistantUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "ASSISTANT_UNAVAILABLE"
    default_message = "The assistant is not available right now. Please try again later."


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "NOT_FOUND"
    default_message = "The requested item was not found."


class ChatTimeoutError(AppError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    error_code = "CHAT_TIMEOUT"
    default_message = "The answer took too long. Please try again or ask a narrower question."


class ToolTimeoutError(AppError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    error_code = "TOOL_TIMEOUT"
    default_message = "A tool took too long to respond."


# --- Handlers ---


def error_details(code: str, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """The inside of an error response. Also used for "error" events in streamed responses."""
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    body: dict[str, Any] = {"code": code, "message": message, "request_id": request_id}
    if extra:
        body.update(extra)
    return body


def _error_body(code: str, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"error": error_details(code, message, extra)}


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    # Client errors are normal events (warning); dependency failures need attention (error).
    log_method = log.warning if exc.status_code < 500 else log.error
    log_method(
        "app_error",
        error_code=exc.error_code,
        error_message=exc.message,
        status_code=exc.status_code,
        path=request.url.path,
        **exc.details,
    )
    return JSONResponse(
        status_code=exc.status_code, content=_error_body(exc.error_code, exc.message), headers=exc.headers
    )


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Tell the user which fields are wrong, but do not echo back the values they sent.
    fields = [
        {"field": ".".join(str(part) for part in err["loc"]), "problem": err["msg"]}
        for err in exc.errors()
    ]
    log.warning("request_validation_failed", path=request.url.path, fields=fields)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=_error_body("VALIDATION_ERROR", "Some fields in the request are invalid.", {"fields": fields}),
    )


_HTTP_ERROR_CODES = {
    status.HTTP_404_NOT_FOUND: "NOT_FOUND",
    status.HTTP_405_METHOD_NOT_ALLOWED: "METHOD_NOT_ALLOWED",
}


async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # Framework errors such as unknown URLs (404): same response shape as our own errors.
    code = _HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_body(code, str(exc.detail)),
        headers=getattr(exc, "headers", None),
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # A bug or unexpected failure: log the full stack trace, return a generic message.
    log.exception("unhandled_error", path=request.url.path, error_type=type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_error_body(AppError.error_code, AppError.default_message),
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, app_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, http_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_error_handler)
