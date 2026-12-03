"""Which role may use which tool, and the check every tool runs before it does anything.

Two layers of access control work together:
1. Documents: rbac.py decides which document collections (access levels) a role may search.
2. Tools (this module): which tools a role may use at all.

Rules:
- Deny by default: a tool missing from TOOL_PERMISSIONS can be used by nobody.
- The role comes from the run's AgentContext, set from the signed-in user by the API. It is
  never a tool argument, so an LLM (or a prompt injection) cannot claim a higher role.
- The check runs INSIDE each tool, not only when choosing tools, so even a tool called by
  mistake (a bug, a manipulated plan) is still refused.
"""

from langgraph.runtime import get_runtime

from app.agents.state import AgentContext
from app.auth.rbac import Role
from app.core.exceptions import AuthorizationError
from app.core.logging import get_logger

log = get_logger(__name__)

ALL_ROLES = frozenset(Role)
ANALYSTS_AND_ADMINS = frozenset({Role.ANALYST, Role.ADMINISTRATOR})

# Tool name -> roles allowed to use it.
TOOL_PERMISSIONS: dict[str, frozenset[Role]] = {
    # Read documents. What each role finds is limited by document access levels (rbac.py).
    "knowledge_search": ALL_ROLES,
    # Research agent (RLM): reads whole documents for questions that span many of them.
    # Same document limits as search: each role only reads the access levels it may see.
    "document_research": ALL_ROLES,
    # Exact counts over the documents the role may read: analysis work, not front-line staff.
    "python_analysis": ANALYSTS_AND_ADMINS,
    # MCP server (mcp_server/server.py): live enterprise data.
    "service_status": ALL_ROLES,  # is a system up? Everyone may need to tell customers
    "employee_directory": ANALYSTS_AND_ADMINS,  # staff contact details: personal data
    "incident_record": ANALYSTS_AND_ADMINS,  # live ticket details
}


def can_use_tool(role: Role, tool_name: str) -> bool:
    return role in TOOL_PERMISSIONS.get(tool_name, frozenset())


def allowed_tools(role: Role) -> list[str]:
    return sorted(name for name, roles in TOOL_PERMISSIONS.items() if role in roles)


def authorize_tool_call(tool_name: str) -> AgentContext:
    """Call at the start of every tool. Returns the caller's context, or raises 403.

    Refuses when there is no signed-in user in the run (deny by default) and when the
    user's role may not use this tool.
    """
    try:
        runtime = get_runtime(AgentContext)
    except RuntimeError:
        runtime = None
    context = getattr(runtime, "context", None)
    if not isinstance(context, AgentContext):
        raise AuthorizationError("This tool needs a signed-in user.", details={"tool": tool_name})
    if not can_use_tool(context.role, tool_name):
        log.warning("tool_denied", tool=tool_name, role=context.role.value, user_id=context.user_id)
        raise AuthorizationError(
            f"Your role ({context.role.value}) may not use the {tool_name} tool.",
            details={"tool": tool_name, "role": context.role.value},
        )
    return context
