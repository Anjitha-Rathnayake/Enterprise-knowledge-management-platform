"""Shows the source documents behind each answer.

Two lists, so the user can check the answer:
- Cited: the [DOC: Section] references in the answer, each marked as verified (it matches a
  retrieved source) or not (the model may have made it up).
- Retrieved: every passage the agents read, with its score and the text itself.
"""

from typing import Any

import streamlit as st

from frontend.turn import TurnState

ACCESS_ICONS = {"internal": "🟢", "confidential": "🟠", "restricted": "🔴"}


def render_citations(citations: list[dict[str, Any]]) -> None:
    for citation in citations:
        label = f"{citation['doc_id']}: {citation['section']}"
        title = f" · {citation['title']}" if citation.get("title") else ""
        if citation.get("verified"):
            st.markdown(f"✅ `{label}`{title}")
        else:
            st.markdown(f"❌ `{label}` · not among the retrieved sources, treat with care")


def render_source(source: dict[str, Any], cited: bool) -> None:
    access = source.get("access_level", "")
    header = f"**{source['citation']}** {'· cited' if cited else ''}"
    st.markdown(header)
    st.caption(
        f"{source.get('title', '')} · {source.get('document_type', '').replace('_', ' ')} · "
        f"{source.get('created_date', '')} · {ACCESS_ICONS.get(access, '')} {access} · score {source.get('score', 0):.3f}"
    )
    st.text(source.get("text", ""))


def render_sources(turn: TurnState) -> None:
    if not turn.citations and not turn.sources:
        return
    cited_keys = {(c["doc_id"], c["section"]) for c in turn.citations}
    with st.expander(f"Sources: {len(turn.citations)} cited, {len(turn.sources)} retrieved"):
        if turn.citations:
            st.markdown("**Cited in the answer**")
            render_citations(turn.citations)
        if turn.sources:
            st.markdown("**Passages the agents read**")
            for source in turn.sources:
                st.divider()
                render_source(source, cited=(source["doc_id"], source["section"]) in cited_keys)
