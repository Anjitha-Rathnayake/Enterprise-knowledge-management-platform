"""The agent graph: how the agents are connected.

    START -> supervisor --knowledge_question--> retrieval_agent --> response_agent -> validator -> memory_agent -> END
                  |  |                                                   ^ ^
                  |  +--research_question--> research_agent (RLM) -------+ |
                  |  +--tool_question------> tool_executor (MCP, analysis)-+ |
                  +-------conversational / out_of_scope / blocked----------+

Guardrails (app/security/): the user's message is cleaned and masked before the graph starts
(runner.py); the supervisor refuses prompt injection; retrieval and research drop passages
that carry instructions; the validator checks every LLM-written answer.

Memory (see app/memory/):
- the checkpointer keeps each conversation's state between turns and restarts,
- the store keeps each user's long-term memories and conversation list; nodes reach it as
  runtime.store.

The research agent handles questions that span many documents (summarise, compare, list
all); see app/rlm/. The tool executor answers live-data and counting questions with the MCP
server's tools and the Python analysis tool; see app/tools/.

Dependencies (LLMs, search tool, settings) are created once and passed into the node
factories. This keeps nodes easy to test (pass fakes) and avoids global state.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from app.agents.nodes.memory import make_memory_node
from app.agents.nodes.research import make_research_node
from app.agents.nodes.response import make_response_node
from app.agents.nodes.retrieval import make_retrieval_node
from app.agents.nodes.supervisor import make_supervisor_node
from app.agents.nodes.tool_executor import make_tool_executor_node
from app.agents.nodes.validator import make_validator_node
from app.agents.state import AgentContext, AgentState, SupervisorDecision
from app.core.config import Settings
from app.core.logging import get_logger
from app.ingestion.loaders import DocumentLoadError
from app.llm.client import build_llm
from app.retrieval.hybrid import build_hybrid_retriever
from app.retrieval.vector_store import create_pinecone_client
from app.rlm.explorer import DocumentLibrary
from app.rlm.planner import ResearchPlan
from app.tools.knowledge_search import make_knowledge_search_tool
from app.tools.mcp_client import McpClient, make_mcp_tools, stdio_server
from app.tools.python_analysis import make_python_analysis_tool

log = get_logger(__name__)

SUPERVISOR = "supervisor"
RETRIEVAL = "retrieval_agent"
RESEARCH = "research_agent"
TOOLS = "tool_executor"
RESPONSE = "response_agent"
VALIDATOR = "validator"
MEMORY = "memory_agent"


@dataclass
class AgentDependencies:
    settings: Settings
    supervisor_llm: Runnable  # returns a SupervisorDecision object
    response_llm: Runnable  # streams text
    small_llm: Runnable  # smaller, faster model: conversation summaries and research reading
    research_planner_llm: Runnable  # returns a ResearchPlan object
    knowledge_search: BaseTool
    tool_llm: Runnable  # chooses tool calls (MCP and analysis tools bound)
    tools: list[BaseTool]  # MCP tools and python_analysis, for the tool agent
    library: DocumentLibrary  # whole documents for the research agent (empty: research is off)


def load_library(settings: Settings) -> DocumentLibrary:
    """The documents for the research agent. If they cannot be loaded, research is switched
    off (research questions go to the retrieval agent instead), and the API still starts."""
    try:
        return DocumentLibrary.from_folder(settings.documents_dir)
    except DocumentLoadError as exc:
        log.warning("research_library_unavailable", error=str(exc)[:300])
        return DocumentLibrary([])


@asynccontextmanager
async def open_agent_dependencies(settings: Settings) -> AsyncIterator[AgentDependencies]:
    """Create the real dependencies and close the Pinecone connection afterwards."""
    async with create_pinecone_client(settings) as client:
        retriever = build_hybrid_retriever(settings, client)
        library = load_library(settings)
        tools = [*make_mcp_tools(McpClient(stdio_server(), settings.mcp_timeout_seconds)),
                 make_python_analysis_tool(library)]
        yield AgentDependencies(
            settings=settings,
            supervisor_llm=build_llm(settings, structured_output=SupervisorDecision),
            response_llm=build_llm(settings, streaming=True),
            small_llm=build_llm(settings, primary_model=settings.llm_fallback_model),
            research_planner_llm=build_llm(settings, structured_output=ResearchPlan),
            knowledge_search=make_knowledge_search_tool(retriever),
            tool_llm=build_llm(settings, tools=tools),
            tools=tools,
            library=library,
        )


# Our own types stored in the graph state. The checkpointer only restores types on this list,
# so a tampered checkpoint cannot make it create arbitrary Python objects.
CHECKPOINT_TYPES = [
    ("app.agents.state", "QueryPlan"),
    ("app.agents.state", "RetrievalReport"),
    ("app.agents.state", "ResearchReport"),
    ("app.agents.state", "ValidationReport"),
    ("app.agents.state", "Citation"),
    ("app.retrieval.models", "RetrievedChunk"),
]


def checkpoint_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


def create_memory_checkpointer() -> InMemorySaver:
    """Conversation memory kept in this process only (lost on restart). For tests and scripts;
    the API uses app.memory.short_term.open_memory_backends."""
    return InMemorySaver(serde=checkpoint_serializer())


def route_after_supervisor(state: AgentState, research_available: bool = True) -> str:
    """Routing is decided in code from the supervisor's intent, not by the LLM."""
    plan = state.get("plan")
    if plan is None:
        return RESPONSE
    if plan.intent == "research_question":
        return RESEARCH if research_available else RETRIEVAL  # top passages beat no answer
    if plan.intent == "tool_question":
        return TOOLS
    return RETRIEVAL if plan.intent == "knowledge_question" else RESPONSE


def build_graph(
    deps: AgentDependencies, checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=AgentContext)

    graph.add_node(SUPERVISOR, make_supervisor_node(deps.supervisor_llm, deps.settings))
    graph.add_node(RETRIEVAL, make_retrieval_node(deps.knowledge_search, deps.settings))
    graph.add_node(RESEARCH, make_research_node(deps.research_planner_llm, deps.small_llm, deps.library, deps.settings))
    graph.add_node(TOOLS, make_tool_executor_node(deps.tool_llm, deps.tools, deps.settings))
    graph.add_node(RESPONSE, make_response_node(deps.response_llm, deps.settings))
    graph.add_node(VALIDATOR, make_validator_node())
    graph.add_node(MEMORY, make_memory_node(deps.small_llm, deps.settings))

    research_available = len(deps.library) > 0
    graph.add_edge(START, SUPERVISOR)
    graph.add_conditional_edges(
        SUPERVISOR, lambda state: route_after_supervisor(state, research_available), [RETRIEVAL, RESEARCH, TOOLS, RESPONSE]
    )
    graph.add_edge(RETRIEVAL, RESPONSE)
    graph.add_edge(RESEARCH, RESPONSE)
    graph.add_edge(TOOLS, RESPONSE)
    graph.add_edge(RESPONSE, VALIDATOR)
    graph.add_edge(VALIDATOR, MEMORY)
    graph.add_edge(MEMORY, END)

    # The checkpointer saves the state after every step, per conversation (thread_id).
    # The store is shared by all conversations (long-term memory, conversation lists).
    return graph.compile(checkpointer=checkpointer, store=store, name="knowledge_assistant")
