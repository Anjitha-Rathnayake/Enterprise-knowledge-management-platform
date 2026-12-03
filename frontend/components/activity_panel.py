"""Live view of what the agents are doing: active node, plan, tool calls, retrieval, research,
memory and citation checks.

The panel is redrawn from a TurnState each time an agent event arrives, so it is live while
the answer streams, and the same drawing code shows earlier turns afterwards.
"""

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from frontend.turn import PIPELINE, TurnState

# Names in the timeline; "guardrails" is the input check that runs before the agents.
NODE_LABELS = {"guardrails": "Guardrails", **PIPELINE}
MASKED_LABELS = {"secret": "a password, PIN or code", "card": "a card number", "nic": "an NIC number",
                 "phone": "a phone number", "email": "an e-mail address", "account": "an account or ID number"}
STATUS_ICONS = {"waiting": "⚪", "running": "⏳", "done": "✅", "skipped": "⏭️"}
INTENT_LABELS = {
    "knowledge_question": "Knowledge question (search the documents)",
    "research_question": "Research question (read and combine many documents)",
    "tool_question": "Live data or count (MCP and analysis tools)",
    "conversational": "Conversational (no search needed)",
    "out_of_scope": "Out of scope (politely declined)",
}


def describe(event: dict[str, Any]) -> str:
    """One readable line per agent event, for the timeline."""
    kind = event.get("type")
    if kind == "node_started":
        return event.get("description", "Started")
    if kind == "plan_ready":
        queries = ", ".join(f"“{q}”" for q in event.get("search_queries", [])) or "none"
        return f"Plan ready ({event.get('planned_by')}): intent **{event.get('intent')}**, searches: {queries}"
    if kind == "tool_call" and "query" not in event.get("args", {}):
        return f"Tool `{event.get('tool')}` with {event.get('args') or 'no arguments'}"
    if kind == "tool_result":
        icons = {"ok": "✅", "denied": "🚫 refused: your role may not use it", "failed": "⚠️ failed"}
        return f"Tool `{event.get('tool')}`: {icons.get(event.get('status'), event.get('status'))}"
    if kind == "tool_call":
        args = event.get("args", {})
        extra = {k: v for k, v in args.items() if k != "query"}
        return f"Tool `{event.get('tool')}` with query “{args.get('query', '')}”" + (f", filters {extra}" if extra else "")
    if kind == "retrieval_retry":
        return f"Retry: {event.get('reason')}"
    if kind == "retrieval_done":
        return f"Retrieval {event.get('status')}: kept {len(event.get('sources', []))} of {event.get('candidates')} candidates"
    if kind == "input_checked":
        if event.get("masked"):
            return "Masked before storing or sending: " + ", ".join(MASKED_LABELS.get(k, k) for k in event["masked"])
        return "Input checked: nothing sensitive to mask"
    if kind == "injection_check":
        patterns = ", ".join(p.replace("_", " ") for p in event.get("patterns", []))
        if event.get("verdict") == "blocked":
            return f"🛡️ Prompt injection blocked ({patterns}); no LLM was called"
        return f"Possible injection pattern noted ({patterns}); not blocked"
    if kind == "passages_dropped":
        return f"🛡️ Dropped {len(event.get('citations', []))} passage(s) with instructions for the assistant: " +             ", ".join(event.get("citations", []))
    if kind == "validation_done":
        status = event.get("status")
        if status == "skipped":
            return "Validation skipped (fixed message, no LLM wrote it)"
        checks = ", ".join(sorted({i["check"] for i in event.get("issues", [])}))
        return f"Answer validation: **{status}**" + (f" ({checks})" if checks else "")
    if kind == "research_plan":
        return (f"Research plan ({event.get('planned_by')}): read {len(event.get('documents', []))} of "
                f"{event.get('considered')} catalog entries; extract: {', '.join(event.get('aspects', []))}")
    if kind == "research_split":
        halves = " | ".join(", ".join(half) for half in event.get("halves", []))
        return f"Batch of {event.get('chars')} characters is over the {event.get('limit')} limit: split in half ({halves})"
    if kind == "research_batch":
        documents = ", ".join(event.get("documents", []))
        if event.get("status") == "failed":
            return f"⚠️ Could not read (depth {event.get('depth')}): {documents}"
        return f"Read (depth {event.get('depth')}): {documents} → {event.get('chars_out')} characters of notes"
    if kind == "research_condense":
        return f"Condensed notes (depth {event.get('depth')}): {event.get('chars_before')} → {event.get('chars_after')} characters"
    if kind == "research_done":
        return (f"Research done: read {len(event.get('read', []))} of {len(event.get('selected', []))} chosen documents "
                f"in {event.get('llm_calls')} LLM calls, depth {event.get('max_depth')}")
    if kind == "response_done":
        if event.get("mode") == "fixed_message":
            return f"Fixed answer ({str(event.get('reason', '')).replace('_', ' ')})"
        return f"Answer written by `{event.get('model')}`"
    if kind == "memory_recalled":
        return f"Recalled {len(event.get('memories', []))} things remembered about you"
    if kind == "memory_done":
        parts = []
        if event.get("saved"):
            parts.append(f"remembered {len(event['saved'])} new")
        if event.get("rejected"):
            parts.append(f"refused {len(event['rejected'])}")
        if event.get("summary_updated"):
            parts.append("updated the conversation summary")
        return "Memory updated: " + (", ".join(parts) if parts else "nothing new to remember")
    if kind == "degraded":
        return f"⚠️ Degraded: {event.get('reason')}"
    return str(kind)


def _seconds_since(start: str, time: str) -> str:
    try:
        return f"{(datetime.fromisoformat(time) - datetime.fromisoformat(start)).total_seconds():5.2f}s"
    except (TypeError, ValueError):
        return ""


def pipeline_markdown(turn: TurnState) -> str:
    """The agents in order with their status, e.g. "✅ Supervisor → ⏳ Retrieval agent → ⚪ Response agent"."""
    steps = " → ".join(f"{STATUS_ICONS[turn.node_status[node]]} {label}" for node, label in PIPELINE.items())
    if turn.active_node:
        state = f"Working: **{PIPELINE[turn.active_node]}**"
    elif turn.finished:
        state = "Stopped with an error" if turn.error else "Finished"
    else:
        state = "Starting…"
    return f"{steps}  \n{state}"


def render_pipeline(turn: TurnState) -> None:
    st.markdown(pipeline_markdown(turn))


def render_plan(turn: TurnState) -> None:
    plan = turn.last("plan_ready")
    if not plan:
        return
    with st.container(border=True):
        st.markdown("**🧭 Supervisor plan**")
        st.markdown(f"Intent: {INTENT_LABELS.get(plan.get('intent'), plan.get('intent'))}")
        if plan.get("standalone_question") and plan["standalone_question"] != turn.question:
            st.markdown(f"Understood as: _{plan['standalone_question']}_")
        if plan.get("search_queries"):
            st.markdown("Searches: " + ", ".join(f"`{q}`" for q in plan["search_queries"]))
        if plan.get("filters"):
            st.markdown(f"Filters: `{plan['filters']}`")
        if plan.get("reference_ids"):
            st.markdown("Reference IDs: " + ", ".join(f"`{i}`" for i in plan["reference_ids"]))
        st.caption(f"Why: {plan.get('reasoning', '')}  ·  planned by {plan.get('planned_by')}")


def render_retrieval(turn: TurnState) -> None:
    calls = [e for e in turn.activity if e.get("type") == "tool_call" and e.get("node") == "retrieval_agent"]
    done = turn.last("retrieval_done")
    if not calls and not done:
        return
    with st.container(border=True):
        st.markdown("**🔎 Retrieval agent**")
        for call in calls:
            st.markdown(f"- {describe(call)}")
        if done:
            namespaces = ", ".join(done.get("namespaces", [])) or "none"
            st.markdown(
                f"Status **{done.get('status')}** · {done.get('candidates')} candidates · "
                f"collections searched: {namespaces}"
            )
            # Final sources carry the dense and keyword parts of the score; while streaming,
            # only the hybrid score from the retrieval event is known yet.
            rows = turn.sources or done.get("sources", [])
            if rows:
                st.dataframe(score_table(rows), hide_index=True, width="stretch")


def render_tools(turn: TurnState) -> None:
    events = [e for e in turn.activity if e.get("node") == "tool_executor" and e.get("type") in {"tool_call", "tool_result"}]
    if not events:
        return
    with st.container(border=True):
        st.markdown("**🧰 Tool agent** (MCP server and Python analysis)")
        for event in events:
            st.markdown(f"- {describe(event)}")


def render_research(turn: TurnState) -> None:
    plan = turn.last("research_plan")
    done = turn.last("research_done")
    if not plan and not done:
        return
    with st.container(border=True):
        st.markdown("**🔬 Research agent (RLM)**")
        if plan:
            st.markdown(
                f"Catalog: **{plan.get('available')}** documents you may read · "
                f"**{plan.get('considered')}** shown to the planner (titles and dates only)"
            )
            st.markdown("Extract from each: " + ", ".join(f"`{a}`" for a in plan.get("aspects", [])))
            st.caption(f"Why: {plan.get('reasoning', '')}  ·  planned by {plan.get('planned_by')}")
        for event in turn.activity:
            if event.get("type") in {"research_split", "research_batch", "research_condense"}:
                st.markdown(f"- {describe(event)}")
        if done:
            read, failed = done.get("read", []), set(done.get("failed", []))
            titles = {d["doc_id"]: d for d in (plan or {}).get("documents", [])}
            rows = [
                {"Document": doc_id, "Title": titles.get(doc_id, {}).get("title", ""),
                 "Date": titles.get(doc_id, {}).get("date", ""),
                 "Read": "❌ failed" if doc_id in failed else ("✅" if doc_id in read else "–")}
                for doc_id in done.get("selected", [])
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.markdown(
                f"Read **{len(read)} of {len(done.get('selected', []))}** · {done.get('llm_calls')} LLM calls · "
                f"recursion depth {done.get('max_depth')}" + (" · notes condensed" if done.get("condensed") else "")
            )


def score_table(sources: list[dict[str, Any]]) -> pd.DataFrame:
    columns = {"citation": "Source", "score": "Hybrid", "dense_score": "Meaning", "keyword_score": "Keyword"}
    frame = pd.DataFrame(sources)
    return frame[[c for c in columns if c in frame]].rename(columns=columns)


def render_response(turn: TurnState) -> None:
    response = turn.last("response_done")
    if not response:
        return
    with st.container(border=True):
        st.markdown("**✍️ Response agent**")
        st.markdown(describe(response))
        citations = turn.citations or response.get("citations", [])
        if citations:
            verified = sum(1 for c in citations if c.get("verified"))
            st.markdown(f"Citation check: **{verified} of {len(citations)}** citations match a retrieved source")
            for citation in citations:
                if not citation.get("verified"):
                    st.markdown(f"- ❌ `{citation['doc_id']}: {citation['section']}` was not among the sources")
        elif response.get("mode") == "llm":
            st.markdown("No citations in this answer.")


def render_guardrails(turn: TurnState) -> None:
    events = [e for e in turn.activity if e.get("type") in {"input_checked", "injection_check", "passages_dropped"}]
    validation = turn.last("validation_done")
    if not events and not validation:
        return
    with st.container(border=True):
        st.markdown("**🛡️ Guardrails**")
        for event in events:
            st.markdown(f"- {describe(event)}")
        if validation:
            st.markdown(f"- {describe(validation)}")
            for issue in validation.get("issues", []):
                st.markdown(f"  - `{issue['check']}`: {issue['detail']}")
            if validation.get("note_added"):
                st.caption("A note under the answer tells you what to check.")


def render_response_citations(turn: TurnState) -> None:
    citations = turn.citations
    if citations:
        verified = sum(1 for c in citations if c.get("verified"))
        st.markdown(f"Citation check: **{verified} of {len(citations)}** citations matched a retrieved source")


def render_memory(turn: TurnState, turns_in_session: int) -> None:
    recalled = (turn.last("memory_recalled") or {}).get("memories", [])
    done = turn.last("memory_done") or {}
    with st.container(border=True):
        st.markdown("**🧠 Memory agent**")
        session = turn.session_id or "new"
        st.markdown(f"Conversation `{session[:8]}…` · turn {turns_in_session}")
        if recalled:
            st.markdown("Used what it remembers about you:")
            for text in recalled:
                st.markdown(f"- {text}")
        for text in done.get("saved", []):
            st.markdown(f"➕ Remembered: _{text}_")
        for reason in done.get("rejected", []):
            st.markdown(f"🛡️ Refused to remember something: {reason}")
        if done.get("summary_updated"):
            st.markdown(f"📝 Summarised {done.get('summarized_messages')} older messages of this conversation")
        st.caption(
            "Recent messages are sent to the agents word for word; older ones as a summary. "
            "Long-term memories can be viewed and deleted in the sidebar."
        )


def render_timeline(turn: TurnState) -> None:
    if not turn.activity:
        return
    with st.expander(f"Timeline ({len(turn.activity)} events)"):
        start = turn.activity[0].get("time", "")
        for event in turn.activity:
            node = NODE_LABELS.get(event.get("node", ""), event.get("node", ""))
            st.markdown(f"`{_seconds_since(start, event.get('time', ''))}` **{node}**: {describe(event)}")
        st.json(turn.activity, expanded=False)


class LiveActivity:
    """The panel while an answer is streaming: one status line plus one new line per event.

    Streamlit's browser side breaks ("Bad delta path") if a whole group of elements is
    replaced many times a second while the answer streams next to it. So the live view only
    replaces a single element (the status line) and otherwise only adds lines. When the turn
    is over, the page reruns once and render_activity_panel() draws the full, detailed panel.
    """

    def __init__(self, parent: Any) -> None:
        with parent:
            st.subheader("Agent activity")
            self.status = st.empty()
            self.lines = st.container()
        self.shown = 0

    def update(self, turn: TurnState) -> None:
        self.status.markdown(pipeline_markdown(turn))
        start = turn.activity[0].get("time", "") if turn.activity else ""
        for event in turn.activity[self.shown :]:
            node = NODE_LABELS.get(event.get("node", ""), event.get("node", ""))
            self.lines.markdown(f"`{_seconds_since(start, event.get('time', ''))}` **{node}**: {describe(event)}")
        self.shown = len(turn.activity)
        if turn.error and turn.finished:
            self.lines.error(turn.error.get("message", "Something went wrong."), icon="🚫")


def render_activity_panel(turn: TurnState | None, turns_in_session: int) -> None:
    st.subheader("Agent activity")
    if turn is None:
        st.caption("Ask a question to see the agents plan, search and answer, step by step.")
        return
    if turn.restored:
        st.caption(
            "This answer is from an earlier session. Its question, answer and citations are kept; "
            "the step-by-step agent activity is only shown for answers given since you opened the page."
        )
        render_response_citations(turn)
        return
    render_pipeline(turn)
    for reason in turn.degraded_reasons:
        st.warning(reason, icon="⚠️")
    if turn.error:
        st.error(turn.error.get("message", "Something went wrong."), icon="🚫")
    render_plan(turn)
    render_retrieval(turn)
    render_research(turn)
    render_tools(turn)
    render_response(turn)
    render_guardrails(turn)
    render_memory(turn, turns_in_session)
    render_timeline(turn)
