"""The agent graph: how the agents are connected.

    START -> supervisor --knowledge_question--> retrieval_agent -> response_agent -> memory_agent -> END
                  |                                                    ^
                  +----------conversational / out_of_scope-------------+

Memory (see app/memory/):
- the checkpointer keeps each conversation's state between turns and restarts,
- the store keeps each user's long-term memories and conversation list; nodes reach it as
  runtime.store.

Later steps add the research agent (RLM), the tool executor (MCP and analysis tools),
the validator and human approval as more nodes and edges here.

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
from app.agents.nodes.response import make_response_node
from app.agents.nodes.retrieval import make_retrieval_node
from app.agents.nodes.supervisor import make_supervisor_node
from app.agents.state import AgentContext, AgentState, SupervisorDecision
from app.core.config import Settings
from app.llm.client import build_llm
from app.retrieval.hybrid import build_hybrid_retriever
from app.retrieval.vector_store import create_pinecone_client
from app.tools.knowledge_search import make_knowledge_search_tool

SUPERVISOR = "supervisor"
RETRIEVAL = "retrieval_agent"
RESPONSE = "response_agent"
MEMORY = "memory_agent"


@dataclass
class AgentDependencies:
    settings: Settings
    supervisor_llm: Runnable  # returns a SupervisorDecision object
    response_llm: Runnable  # streams text
    summary_llm: Runnable  # smaller model, summarises older turns
    knowledge_search: BaseTool


@asynccontextmanager
async def open_agent_dependencies(settings: Settings) -> AsyncIterator[AgentDependencies]:
    """Create the real dependencies and close the Pinecone connection afterwards."""
    async with create_pinecone_client(settings) as client:
        retriever = build_hybrid_retriever(settings, client)
        yield AgentDependencies(
            settings=settings,
            supervisor_llm=build_llm(settings, structured_output=SupervisorDecision),
            response_llm=build_llm(settings, streaming=True),
            summary_llm=build_llm(settings, primary_model=settings.llm_fallback_model),
            knowledge_search=make_knowledge_search_tool(retriever),
        )


# Our own types stored in the graph state. The checkpointer only restores types on this list,
# so a tampered checkpoint cannot make it create arbitrary Python objects.
CHECKPOINT_TYPES = [
    ("app.agents.state", "QueryPlan"),
    ("app.agents.state", "RetrievalReport"),
    ("app.agents.state", "Citation"),
    ("app.retrieval.models", "RetrievedChunk"),
]


def checkpoint_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


def create_memory_checkpointer() -> InMemorySaver:
    """Conversation memory kept in this process only (lost on restart). For tests and scripts;
    the API uses app.memory.short_term.open_memory_backends."""
    return InMemorySaver(serde=checkpoint_serializer())


def route_after_supervisor(state: AgentState) -> str:
    """Routing is decided in code from the supervisor's intent, not by the LLM."""
    plan = state.get("plan")
    return RETRIEVAL if plan is not None and plan.intent == "knowledge_question" else RESPONSE


def build_graph(
    deps: AgentDependencies, checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=AgentContext)

    graph.add_node(SUPERVISOR, make_supervisor_node(deps.supervisor_llm, deps.settings))
    graph.add_node(RETRIEVAL, make_retrieval_node(deps.knowledge_search, deps.settings))
    graph.add_node(RESPONSE, make_response_node(deps.response_llm, deps.settings))
    graph.add_node(MEMORY, make_memory_node(deps.summary_llm, deps.settings))

    graph.add_edge(START, SUPERVISOR)
    graph.add_conditional_edges(SUPERVISOR, route_after_supervisor, [RETRIEVAL, RESPONSE])
    graph.add_edge(RETRIEVAL, RESPONSE)
    graph.add_edge(RESPONSE, MEMORY)
    graph.add_edge(MEMORY, END)

    # The checkpointer saves the state after every step, per conversation (thread_id).
    # The store is shared by all conversations (long-term memory, conversation lists).
    return graph.compile(checkpointer=checkpointer, store=store, name="knowledge_assistant")
