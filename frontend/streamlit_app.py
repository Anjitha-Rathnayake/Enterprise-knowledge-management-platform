"""Streamlit chat app: sign in, chat with the assistant, watch the agents work.

Run from the project folder, with the API already running (uvicorn app.main:app):
    streamlit run frontend/streamlit_app.py

Pages:
    sign-in   user ID and password -> a login token from the API
    chat      sidebar: who you are (role, what you may see and use), new conversation,
                       sign out, service status
              left:    the chat, answers streaming word by word, with sources
              right:   the agent activity panel: plan, tool calls, retrieval, citation checks

Streamlit runs this script from top to bottom on every interaction. Everything that must
survive between runs (login token, conversation turns, session ID) lives in st.session_state,
which belongs to this browser tab only. The token is never written to disk.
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

ACCESS_ICONS = {"internal": "🟢", "confidential": "🟠", "restricted": "🔴"}
DEMO_ACCOUNTS = """
| User ID | Password | Role | Can search |
|---|---|---|---|
| `viewer.demo` | `Viewer#2026` | viewer | 🟢 internal |
| `analyst.demo` | `Analyst#2026` | analyst | 🟢 internal, 🟠 confidential |
| `admin.demo` | `Admin#2026` | administrator | 🟢 🟠 and 🔴 restricted |
"""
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


def sign_out(notice: str | None = None) -> None:
    """Forget the token and the conversation. The API keeps no session to close."""
    st.session_state.token = None
    st.session_state.user = None
    st.session_state.notice = notice
    start_new_conversation()


def queue_question() -> None:
    """Chat box callback: keep the question for this run, which then blocks the chat box."""
    st.session_state.pending_question = st.session_state.chat_box


if "token" not in st.session_state:
    sign_out()


@st.cache_data(ttl=15, show_spinner=False)
def load_readiness() -> dict:
    return ApiClient(API_BASE_URL).readiness()


# --- Sign-in page -----------------------------------------------------------------------


def show_sign_in() -> None:
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.title("🏦 Northwind Knowledge Assistant")
        st.caption("Commercial Bank · internal use only")
        if st.session_state.notice:
            st.warning(st.session_state.notice, icon="🔒")
        with st.form("sign_in"):
            username = st.text_input("User ID")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            try:
                result = ApiClient(API_BASE_URL).login(username.strip(), password)
            except ApiError as exc:
                st.error(exc.message, icon="🚫")
            else:
                st.session_state.token = result["access_token"]
                st.session_state.user = result["user"]
                st.session_state.notice = None
                start_new_conversation()
                st.rerun()
        with st.expander("Demo accounts"):
            st.markdown(DEMO_ACCOUNTS)
            st.caption("Each role sees different documents, so the same question can get different answers.")


if not st.session_state.token:
    show_sign_in()
    st.stop()


# --- Signed in --------------------------------------------------------------------------

user: dict = st.session_state.user
turns: list[TurnState] = st.session_state.turns
# The question sent in this run, if any. Taken out of the session state at once, so an
# interrupted run can never send it twice.
question: str | None = st.session_state.pop("pending_question", None)
busy = question is not None  # while an answer streams, inputs that would interrupt it are off

with st.sidebar:
    st.title("🏦 Northwind")
    st.caption("Commercial Bank · Knowledge Assistant")
    st.markdown(f"**{user['display_name']}**  \n`{user['user_id']}` · role `{user['role']}`")
    levels = " ".join(f"{ACCESS_ICONS.get(level, '')} {level}" for level in user["access_levels"])
    st.caption(f"Can search: {levels}")
    st.caption("Tools: " + ", ".join(f"`{tool}`" for tool in user["allowed_tools"]))
    st.button("Sign out", on_click=sign_out, disabled=busy, width="stretch")

    st.divider()
    st.button("➕ New conversation", on_click=start_new_conversation, disabled=busy, width="stretch")
    if st.session_state.session_id:
        st.caption(f"Conversation `{st.session_state.session_id[:8]}…` · {len(turns)} turns")

    with st.expander("Service status"):
        try:
            readiness = load_readiness()
            st.markdown(f"Overall: **{readiness['status']}**")
            for check, ok in readiness["checks"].items():
                st.markdown(f"{'✅' if ok else '⚠️'} {check.replace('_', ' ')}")
        except ApiError as exc:
            st.markdown(f"⚠️ {exc.message}")
        st.caption(f"API: {API_BASE_URL}")

st.title("Knowledge Assistant")
st.caption("Answers come only from the bank's internal documents, with sources you can check.")

# The chat box is always pinned to the bottom of the page, wherever it is in the script.
# While an answer streams it is disabled, so a new question cannot cut the answer off.
st.chat_input(
    "Waiting for the answer…" if busy else "Ask about policies, incidents, runbooks, products…",
    key="chat_box",
    max_chars=MAX_MESSAGE_CHARS,
    disabled=busy,
    on_submit=queue_question,
)

chat_col, activity_col = st.columns([3, 2], gap="large")

with chat_col:
    if not turns and not busy:
        st.info("Try asking:\n\n" + "\n".join(f"- {q}" for q in EXAMPLE_QUESTIONS), icon="💬")
    for turn in turns:
        render_turn(turn)

with activity_col:
    if busy:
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
    client = ApiClient(API_BASE_URL, st.session_state.token)
    with chat_col:
        stream_turn(turn, client.stream_chat(question, st.session_state.session_id), on_activity=live.update)

    if turn.error and turn.error.get("code") == "NOT_AUTHENTICATED":
        sign_out("Your session has expired. Please sign in again.")
    else:
        turns.append(turn)
        st.session_state.session_id = turn.session_id or st.session_state.session_id
    st.rerun()  # draw the finished turn from session state, with its full activity panel
