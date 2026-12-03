"""Health check endpoints.

Two separate checks, as is standard for services run in containers:
- /health        Liveness. "Is the process alive?" Always cheap, never calls other services.
                 If this fails, the container should be restarted.
- /health/ready  Readiness. "Can it serve chat requests right now?" Reports each dependency.
                 Returns 200 with status "degraded" rather than failing, because the app can
                 still answer some requests when a dependency is down (graceful degradation).

Readiness checks configuration and whether the agent graph was built at startup. Live checks
of Groq, Pinecone and the MCP server can be added here.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.api.schemas import HealthResponse, ReadinessResponse
from app.core.config import Settings, get_settings

router = APIRouter(prefix="/health", tags=["health"])

SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("", response_model=HealthResponse, summary="Liveness check")
async def liveness(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(app=settings.app_name, version=settings.app_version, environment=settings.app_env)


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness check")
async def readiness(request: Request, settings: SettingsDep) -> ReadinessResponse:
    missing = settings.missing_secrets()
    checks = {
        "llm_configured": "LLM_API_KEY" not in missing,
        "vector_store_configured": "PINECONE_API_KEY" not in missing,
        "tracing_configured": "LANGSMITH_API_KEY" not in missing,
        "agents_ready": getattr(request.app.state, "agent_graph", None) is not None,
        # False: conversations and memories are kept in RAM only and lost on restart.
        "memory_persistent": getattr(request.app.state, "memory_persistent", False),
    }
    return ReadinessResponse(
        status="ready" if all(checks.values()) else "degraded",
        checks=checks,
        missing_configuration=missing,
    )
