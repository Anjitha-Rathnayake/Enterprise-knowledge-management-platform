"""Chat window: earlier turns, and the answer streaming in for the current one."""

from collections.abc import Callable, Iterator

import streamlit as st

from frontend.api_client import ApiError, StreamEvent
from frontend.components.sources import render_sources
from frontend.turn import TurnState

ASSISTANT_AVATAR = "🏦"


def render_turn(turn: TurnState) -> None:
    """A finished turn: the question, the answer (or what went wrong) and its sources."""
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        if turn.answer:
            st.markdown(turn.answer)
        if turn.error:
            st.error(turn.error.get("message", "Something went wrong."), icon="🚫")
        render_sources(turn)


def stream_turn(
    turn: TurnState, events: Iterator[StreamEvent], on_activity: Callable[[TurnState], None]
) -> None:
    """Show the answer word by word while the events arrive.

    Answer tokens go to the chat; every other event updates the turn and calls on_activity,
    which redraws the activity panel. Problems are stored on the turn, never raised, so the
    page always ends in a clean state.
    """

    def answer_tokens() -> Iterator[str]:
        for event in events:
            turn.apply(event)
            if event.event == "token":
                yield event.data["text"]
            else:
                on_activity(turn)

    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            # No spinner here: replacing elements while streaming can break the browser view;
            # progress is shown in the activity panel instead.
            st.write_stream(answer_tokens())
        except ApiError as exc:
            turn.error = {"code": exc.code, "message": exc.message}
            turn.finished = True
            on_activity(turn)
