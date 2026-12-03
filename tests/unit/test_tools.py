"""Tests for the tool agent: the MCP server and client, the Python analysis tool, permissions,
and failures."""

import json

import pytest
from langchain_core.messages import AIMessage
from mcp.client.stdio import StdioServerParameters

from app.agents.prompts import TOOLS_DENIED_MESSAGE, TOOLS_UNAVAILABLE_MESSAGE
from app.auth.rbac import Role
from app.core.exceptions import MCPServiceError
from app.tools.mcp_client import McpClient, stdio_server
from app.tools.python_analysis import AnalysisInput
from mcp_server import server as mcp
from tests.fakes import Harness, decision

TOOL_QUESTION = decision(intent="tool_question", standalone_question="What is the status of INC-2026-033?",
                         search_queries=[])

# --- MCP server (dummy enterprise data) -------------------------------------------------


def test_server_tools_filter_their_data():
    assert [s["service"] for s in mcp.get_service_status("card")["services"]] == ["Card Authorization (POS)"]
    assert len(mcp.get_service_status()["services"]) == 8
    on_call = mcp.find_employee("payments", on_call_only=True)["employees"]
    assert [e["name"] for e in on_call] == ["Nadeesha Perera"]
    assert mcp.get_incident_record("inc-2026-014-rca")["record"]["status"] == "closed"  # document ID -> incident
    assert mcp.get_incident_record("INC-2099-001")["record"] is None


async def test_client_speaks_mcp_to_the_server():
    text = await McpClient(mcp.server, timeout_seconds=10).call("get_incident_record", {"incident_id": "INC-2026-033"})

    assert json.loads(text)["record"]["status"] == "monitoring"


async def test_client_reaches_the_server_as_a_separate_process():
    # The way the API uses it: start "python -m mcp_server.server" and talk over stdin/stdout.
    text = await McpClient(stdio_server(), timeout_seconds=30).call("get_service_status", {"service": "atm"})

    assert json.loads(text)["services"][0]["status"] == "maintenance"


async def test_an_unreachable_server_raises_a_service_error():
    client = McpClient(StdioServerParameters(command="no-such-mcp-server-command"), timeout_seconds=5)

    with pytest.raises(MCPServiceError):
        await client.call("get_service_status", {})


# --- Through the tool agent ----------------------------------------------------------------


async def test_analyst_gets_a_live_incident_record_with_a_verified_citation():
    harness = Harness(supervisor=TOOL_QUESTION, tool_calls=[("incident_record", {"incident_id": "INC-2026-033"})],
                      answer="It is being monitored [MCP-INCIDENT-RECORD: Result].")

    result = await harness.ask("What is the status of INC-2026-033?", role=Role.ANALYST)

    assert result["tool_runs"] == [{"tool": "incident_record", "args": {"incident_id": "INC-2026-033"}, "status": "ok"}]
    assert "Query performance test" in harness.response_inputs[-1][0].content  # the live record is the source
    assert result["citations"][0].verified
    assert harness.retriever.calls == []  # no document search needed


async def test_a_tool_the_role_may_not_use_is_refused():
    harness = Harness(supervisor=TOOL_QUESTION, tool_calls=[("employee_directory", {"query": "payments"})])

    result = await harness.ask("Who is on call in payments?", role=Role.VIEWER)

    assert result["tool_runs"][0]["status"] == "denied"
    assert result["answer"] == TOOLS_DENIED_MESSAGE
    assert harness.response_calls == 0


async def test_the_allowed_part_is_answered_when_another_tool_is_refused():
    harness = Harness(supervisor=TOOL_QUESTION, tool_calls=[("service_status", {"service": "atm"}),
                                                            ("employee_directory", {"query": "it operations"})])

    result = await harness.ask("Is the ATM network up and who owns it?", role=Role.VIEWER)

    assert [run["status"] for run in result["tool_runs"]] == ["ok", "denied"]
    assert harness.response_calls == 1
    assert "Ishara" not in harness.response_inputs[-1][0].content  # no directory data leaked


async def test_mcp_server_down_gives_a_fixed_message():
    down = McpClient(StdioServerParameters(command="no-such-mcp-server-command"), timeout_seconds=5)
    harness = Harness(supervisor=TOOL_QUESTION, mcp=down, tool_calls=[("service_status", {})])

    result = await harness.ask("Is everything up?", role=Role.ANALYST)

    assert result["tool_runs"][0]["status"] == "failed"
    assert result["answer"] == TOOLS_UNAVAILABLE_MESSAGE


async def test_the_prompt_lists_only_the_roles_tools():
    seen = []

    def choose(messages):
        seen.append(messages[0].content)
        return []

    harness = Harness(supervisor=TOOL_QUESTION, tool_calls=choose)
    await harness.ask("Is everything up?", role=Role.VIEWER)

    assert "may use: service_status." in seen[0]  # not the directory, records or analysis


# --- Python analysis -----------------------------------------------------------------------


async def test_analysis_counts_exactly_and_only_what_the_role_may_read():
    args = {"document_types": ["incident_report"], "group_by": "department"}
    analyst = Harness(supervisor=TOOL_QUESTION, tool_calls=[("python_analysis", args)])
    admin = Harness(supervisor=TOOL_QUESTION, tool_calls=[("python_analysis", args)])

    await analyst.ask("How many incidents per department?", role=Role.ANALYST)
    await admin.ask("How many incidents per department?", role=Role.ADMINISTRATOR)

    analyst_result = analyst.response_inputs[-1][0].content
    assert "Matching documents: 3" in analyst_result and "- payments: 2" in analyst_result
    assert "security" not in analyst_result.split("Count by")[1]  # the restricted annex is not counted
    assert "Matching documents: 4" in admin.response_inputs[-1][0].content


async def test_analysis_is_refused_for_viewers():
    harness = Harness(supervisor=TOOL_QUESTION, tool_calls=[("python_analysis", {"group_by": "month"})])

    result = await harness.ask("How many documents per month?", role=Role.VIEWER)

    assert result["answer"] == TOOLS_DENIED_MESSAGE


def test_analysis_arguments_are_validated():
    with pytest.raises(ValueError):
        AnalysisInput(group_by="password")
    with pytest.raises(ValueError):
        AnalysisInput(date_from="2026-12-01", date_to="2026-01-01")


async def test_a_second_round_fetches_the_missing_part_and_repeats_nothing():
    def one_call_per_reply(messages):
        results = [m for m in messages if m.type == "tool"]
        if not results:
            return AIMessage("", tool_calls=[{"name": "service_status", "args": {"service": "card"}, "id": "a"}])
        if len(results) == 1:  # asks again for the first call too: it must not run twice
            return AIMessage("", tool_calls=[{"name": "service_status", "args": {"service": "card"}, "id": "b"},
                                             {"name": "employee_directory", "args": {"query": "card"}, "id": "c"}])
        return AIMessage("Done.")

    harness = Harness(supervisor=TOOL_QUESTION, tool_llm=one_call_per_reply)

    result = await harness.ask("Is the card system up and who is on call?", role=Role.ANALYST)

    assert [run["tool"] for run in result["tool_runs"]] == ["service_status", "employee_directory"]
    assert "Dilini Wickramasinghe" in harness.response_inputs[-1][0].content


async def test_tool_answers_are_validated_against_the_tool_results():
    harness = Harness(supervisor=TOOL_QUESTION, tool_calls=[("service_status", {"service": "card"})],
                      answer="Degraded as of 2024\u201112\u201104 [MCP\u2011SERVICE\u2011STATUS: Result].")

    result = await harness.ask("Is card authorization up?", role=Role.ANALYST)

    assert result["citations"][0].doc_id == "MCP-SERVICE-STATUS" and result["citations"][0].verified
    assert result["validation"].status == "flagged"  # the source says 2026, not 2024
    assert "2024" in result["validation"].issues[0]["detail"]


def test_citation_with_a_source_prefix_or_unicode_hyphens_is_recognised():
    from app.agents.citations import normalize_citations

    text = normalize_citations("Done [Source: MCP-INCIDENT-RECORD: Result] and 【INC\u20112026\u2011033: Summary】.")

    assert text == "Done [MCP-INCIDENT-RECORD: Result] and [INC-2026-033: Summary]."
