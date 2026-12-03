"""What the assistant remembers about the signed-in user, and how to make it forget.

GET    /memory               every long-term memory about me
DELETE /memory/{memory_id}   forget one
DELETE /memory               forget everything

Users can always see and delete what is kept about them: a basic expectation for any system
holding personal data, and a requirement in most data protection rules.
"""

from fastapi import APIRouter, Path, Response

from app.api.dependencies import AgentGraph, CurrentUser
from app.api.schemas import DeletedCount, MemoryOut
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.memory.long_term import delete_all_memories, delete_memory, load_memories

log = get_logger(__name__)

router = APIRouter(prefix="/memory", tags=["memory"])

MemoryIdPath = Path(pattern=r"^[a-f0-9]{32}$")


@router.get("", response_model=list[MemoryOut], summary="What the assistant remembers about me")
async def list_memories(user: CurrentUser, graph: AgentGraph) -> list[MemoryOut]:
    if graph.store is None:
        return []
    memories = await load_memories(graph.store, user.user_id)
    return [MemoryOut(memory_id=m.memory_id, text=m.text, created_at=m.created_at) for m in memories]


@router.delete("/{memory_id}", status_code=204, summary="Forget one memory")
async def forget(user: CurrentUser, graph: AgentGraph, memory_id: str = MemoryIdPath) -> Response:
    if graph.store is None or not await delete_memory(graph.store, user.user_id, memory_id):
        raise NotFoundError("Memory not found.")
    log.info("memory_deleted")
    return Response(status_code=204)


@router.delete("", response_model=DeletedCount, summary="Forget everything about me")
async def forget_all(user: CurrentUser, graph: AgentGraph) -> DeletedCount:
    deleted = await delete_all_memories(graph.store, user.user_id) if graph.store is not None else 0
    log.info("memory_cleared", deleted=deleted)
    return DeletedCount(deleted=deleted)
