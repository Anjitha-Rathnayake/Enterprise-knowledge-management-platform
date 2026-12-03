"""Pydantic request and response models for the API.

Response models document the API (they appear in /docs) and guarantee the shape
of what the server returns.
"""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness: the API process is running."""

    status: Literal["ok"] = "ok"
    app: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    """Readiness: whether the API has what it needs to serve chat requests."""

    status: Literal["ready", "degraded"]
    checks: dict[str, bool] = Field(description="Each dependency and whether it is available.")
    missing_configuration: list[str] = Field(default_factory=list)
