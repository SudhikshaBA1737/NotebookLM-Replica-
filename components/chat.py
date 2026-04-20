from __future__ import annotations

import streamlit as st


def render_chat_history(messages: list[dict]) -> None:
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def render_chat_input() -> str | None:
    return st.chat_input("Ask questions about your PDFs or combine them with web search...")
