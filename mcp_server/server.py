"""MCP server with dummy enterprise data: service status, employee directory, incident records.

Documents say what HAPPENED. This server answers what is true NOW: which systems are up,
who is on call, whether an incident's corrective actions are done. In a real bank these
tools would call the monitoring system, the HR directory and the ticketing system; here they
read mcp_server/data/enterprise_data.json (fictional data).

MCP (Model Context Protocol) is the standard way to offer tools to AI applications: any MCP
client can list these tools and call them, without code specific to this project.

Run on its own (stdio transport, as the API starts it):
    python -m mcp_server.server
The API does not need it running in advance: app/tools/mcp_client.py starts it per call.

The server is read-only and returns only the fields listed here. Who may call which tool is
decided by the API (app/tools/registry.py), which knows the signed-in user; this server
trusts its caller, so it must never be exposed directly to users.
"""

import json
from functools import cache
from pathlib import Path

from mcp.server.mcpserver import MCPServer

DATA_FILE = Path(__file__).parent / "data" / "enterprise_data.json"
MAX_RESULTS = 10

server = MCPServer("northwind-enterprise-data")


@cache
def data() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def _matches(query: str, *values: str) -> bool:
    words = query.lower().split()
    text = " ".join(values).lower()
    return all(word in text for word in words)


@server.tool()
def get_service_status(service: str = "") -> dict:
    """Current status of the bank's systems (operational, degraded, maintenance, down), with
    30-day uptime and the last incident. Leave service empty for all systems."""
    services = [s for s in data()["services"] if not service or _matches(service, s["service"])]
    return {"as_of": data()["as_of"], "services": services[:MAX_RESULTS]}


@server.tool()
def find_employee(query: str = "", on_call_only: bool = False) -> dict:
    """Look up staff by name, job title or team: extension and whether they are on call now."""
    people = [
        e for e in data()["employees"]
        if (not query or _matches(query, e["name"], e["title"], e["team"])) and (e["on_call"] or not on_call_only)
    ]
    return {"as_of": data()["as_of"], "employees": people[:MAX_RESULTS]}


@server.tool()
def get_incident_record(incident_id: str) -> dict:
    """The live ticket of an incident (e.g. INC-2026-014): status, severity, owner team and the
    progress of each corrective action."""
    wanted = incident_id.strip().upper()
    for record in data()["incidents"]:
        if wanted.startswith(record["incident_id"]):  # INC-2026-014-RCA -> INC-2026-014
            return {"as_of": data()["as_of"], "record": record}
    return {"as_of": data()["as_of"], "record": None, "message": f"No incident record for {wanted}."}


if __name__ == "__main__":
    server.run()  # stdio
