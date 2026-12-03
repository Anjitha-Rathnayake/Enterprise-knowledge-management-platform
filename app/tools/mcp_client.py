"""MCP client: the enterprise data server's tools (mcp_server/server.py) as agent tools.

    service_status       which systems are up now             all roles
    employee_directory   who is who, extensions, on call      analysts, administrators
    incident_record      live ticket: status, action progress analysts, administrators

Each tool, like every tool here, checks the caller's role first (registry.py); the MCP server
itself trusts its caller, so the permission check must happen on this side.

Connection: each call starts the server as a subprocess and talks MCP over its stdin/stdout
(stdio transport), so nothing extra has to be running. That costs about 3 seconds per call
(Python starting up); a production setup would run the server once and connect over HTTP
(the same Client class takes a URL). Tests connect to the server object in-process instead,
through the same MCP protocol.

Failures (server missing, timeout, tool error) become MCPServiceError, which the tool agent
reports as "unavailable" instead of failing the whole answer.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from pydantic import BaseModel, Field

from app.core.exceptions import MCPServiceError
from app.core.logging import get_logger
from app.retrieval.filters import ReferenceId
from app.tools.registry import authorize_tool_call

log = get_logger(__name__)

PROJECT_DIR = Path(__file__).resolve().parents[2]


def stdio_server() -> StdioServerParameters:
    """How to start the MCP server: this Python, from the project folder."""
    return StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(PROJECT_DIR))


class McpClient:
    def __init__(self, server: Any, timeout_seconds: float):
        self.server = server  # StdioServerParameters, a URL, or (in tests) the server object
        self.timeout_seconds = timeout_seconds

    async def call(self, tool: str, arguments: dict[str, Any]) -> str:
        """The tool's result as text (JSON). Raises MCPServiceError on any failure."""
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with Client(self.server, read_timeout_seconds=self.timeout_seconds) as client:
                    result = await client.call_tool(tool, arguments)
        except Exception as exc:  # server missing, crashed, timed out, protocol error
            log.warning("mcp_call_failed", tool=tool, error_type=type(exc).__name__)
            raise MCPServiceError(details={"tool": tool}) from exc
        text = "\n".join(part.text for part in result.content if getattr(part, "text", None))
        if result.is_error:
            log.warning("mcp_tool_error", tool=tool)
            raise MCPServiceError(details={"tool": tool})
        return text


class ServiceStatusInput(BaseModel):
    service: str = Field(default="", max_length=80, description="A system name, e.g. 'payment gateway'. Empty for all.")


class EmployeeInput(BaseModel):
    query: str = Field(default="", max_length=80, description="Name, job title or team, e.g. 'payments' or 'DBA'.")
    on_call_only: bool = Field(default=False, description="Only people on call now.")


class IncidentRecordInput(BaseModel):
    incident_id: ReferenceId = Field(description="Incident ID, e.g. INC-2026-014.")


def make_mcp_tools(client: McpClient) -> list[BaseTool]:
    def mcp_tool(name: str, mcp_name: str, description: str, schema: type[BaseModel]) -> BaseTool:
        async def run(**arguments: Any) -> str:
            authorize_tool_call(name)  # deny by default; the role comes from the signed-in user
            return await client.call(mcp_name, arguments)

        return StructuredTool.from_function(coroutine=run, name=name, description=description, args_schema=schema)

    return [
        mcp_tool("service_status", "get_service_status",
                 "Current status of the bank's systems (up, degraded, maintenance), uptime and last incident.",
                 ServiceStatusInput),
        mcp_tool("employee_directory", "find_employee",
                 "Staff directory: name, job title, team, phone extension and who is on call now.",
                 EmployeeInput),
        mcp_tool("incident_record", "get_incident_record",
                 "Live incident ticket: status, severity, owner team and progress of each corrective action.",
                 IncidentRecordInput),
    ]
