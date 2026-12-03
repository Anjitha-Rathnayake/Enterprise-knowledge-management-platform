"""Streamlit chat app: pick a user, chat with the assistant, watch the agents work.

Run from the project folder, with the API already running (uvicorn app.main:app):
    streamlit run frontend/streamlit_app.py

Layout:
    sidebar   who you are (role and what you may see), new conversation, service status
    left      the chat, answers streaming word by word, with sources under each answer
    right     the agent activity panel: plan, tool calls, retrieval scores, citation checks

Streamlit runs this script from top to bottom on every interaction. Everything that must
survive between runs (the turns of the conversation, the session ID) lives in st.session_state.
"""

import os
import sys
from pathlib import Path

# Streamlit puts only this file's folder on the import path; add the project folder so
# "frontend.*" imports work the same here as in the tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the project folder

import streamlit as st  # noqa: E402
from dotenv import dotenv_values  # noqa: E402

from frontend.api_client import ApiClient, ApiError  # noqa: E402
from frontend.components.activity_panel import LiveActivity, render_activity_panel  # noqa: E402
from frontend.components.chat import render_turn, stream_turn  # noqa: E402
from frontend.turn import TurnState  # noqa: E402

# Only API_BASE_URL is needed, from the environment or the .env file. The .env is read, not
# loaded into the environment: the UI has no business holding the backend's API keys.
PROJECT_DIR = Path(__file__).resolve().parents[1]
API_BASE_URL = (
    os.getenv("API_BASE_URL") or dotenv_values(PROJECT_DIR / ".env").get("API_BASE_URL") or "http://localhost:8000"
)
MAX_MESSAGE_CHARS = 2000  # same limit as the API

# Demo accounts (defined in app/auth/users.py). Step 8 replaces this picker with a login form.
DEMO_USERS = ["viewer.demo", "analyst.demo", "admin.demo"]
ACCESS_ICONS = {"internal": "🟢", "confidential": "🟠", "restricted": "🔴"}

EXAMPLE_QUESTIONS = [
    "How many days of annual leave do staff get?",
    "What caused INC-2026-014 and what are the corrective actions?",
    "What is the runbook for a failed card payment batch?",
]

st.set_page_config(page_title="Northwind Knowledge Assistant", page_icon="🏦", layout="wide")


# --- Session state --------------------------------------------------------------------

def start_new_conversation() -> None:
    st.session_state.turns = []
    st.session_state.session_id = None
    st.session_state.selected_turn = None


if "turns" not in st.session_state:
    start_new_conversation()
    st.session_state.user_id = DEMO_USERS[1]


@st.cache_data(ttl=60, show_spinner=False)
def load_user(user_id: str) -> dict:
    return ApiClient(API_BASE_URL, user_id).me()


@st.cache_data(ttl=15, show_spinner=False)
def load_readiness() -> dict:
    return ApiClient(API_BASE_URL, DEMO_USERS[0]).readiness()


# --- Sidebar: user, conversation, service status ----------------------------------------

with st.sidebar:
    st.title("🏦 Northwind")
    st.caption("Commercial Bank · Knowledge Assistant")

    user_id = st.selectbox(
        "Signed in as (demo)",
        DEMO_USERS,
        key="user_id",
        on_change=start_new_conversation,  # conversations belong to one user
        help="Each demo user has a different role, so sees different documents.",
    )
    user, connected = None, False
    try:
        user = load_user(user_id)
        connected = True
    except ApiError as exc:
        st.error(exc.message, icon="🔌")

    if user:
        st.markdown(f"**{user['display_name']}**  \nRole: `{user['role']}` · {user['department'].replace('_', ' ')}")
        levels = " ".join(f"{ACCESS_ICONS.get(level, '')} {level}" for level in user["access_levels"])
        st.caption(f"Can search: {levels}")

    st.divider()
    st.button("➕ New conversation", on_click=start_new_conversation, width="stretch")
    if st.session_state.session_id:
        st.caption(f"Conversation `{st.session_state.session_id[:8]}…` · {len(st.session_state.turns)} turns")

    with st.expander("Service status"):
        try:
            readiness = load_readiness()
            st.markdown(f"Overall: **{readiness['status']}**")
            for check, ok in readiness["checks"].items():
                st.markdown(f"{'✅' if ok else '⚠️'} {check.replace('_', ' ')}")
        except ApiError as exc:
            st.markdown(f"⚠️ {exc.message}")
        st.caption(f"API: {API_BASE_URL}")


# --- Main area: chat on the left, agent activity on the right ---------------------------

st.title("Knowledge Assistant")
st.caption("Answers come only from the bank's internal documents, with sources you can check.")

# Read the chat box first: on a run with a new question, the activity column shows the live
# view instead of the previous turn's panel. (The chat box is always pinned to the bottom of
# the page, wherever it appears in the script.)
question = st.chat_input(
    "Ask about policies, incidents, runbooks, products…" if connected else "The assistant is not reachable",
    max_chars=MAX_MESSAGE_CHARS,
    disabled=not connected,
)

chat_col, activity_col = st.columns([3, 2], gap="large")
turns: list[TurnState] = st.session_state.turns

with chat_col:
    if not turns and not question:
        st.info("Try asking:\n\n" + "\n".join(f"- {q}" for q in EXAMPLE_QUESTIONS), icon="💬")
    for turn in turns:
        render_turn(turn)

with activity_col:
    if question:
        live = LiveActivity(st.container())
    else:
        # Which turn the panel explains: the latest by default, or one the user picks.
        shown = turns[-1] if turns else None
        if len(turns) > 1:
            labels = [f"{i + 1}. {t.question[:50]}" for i, t in enumerate(turns)]
            choice = st.selectbox("Explain turn", labels, index=len(turns) - 1)
            shown = turns[labels.index(choice)]
        render_activity_panel(shown, turns.index(shown) + 1 if shown else 0)

if question:
    turn = TurnState(question)
    client = ApiClient(API_BASE_URL, user_id)
    with chat_col:
        stream_turn(turn, client.stream_chat(question, st.session_state.session_id), on_activity=live.update)

    turns.append(turn)
    st.session_state.session_id = turn.session_id or st.session_state.session_id
    st.rerun()  # draw the finished turn from session state, with its full activity panel
