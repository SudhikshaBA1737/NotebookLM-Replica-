from __future__ import annotations

from pathlib import Path

import streamlit as st


def render_sidebar(available_documents: list[str]) -> dict:
    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Uploaded PDFs are stored locally and indexed into ChromaDB.",
        )

        st.subheader("Document Filter")
        selected_documents: list[str] = []
        if available_documents:
            for filename in available_documents:
                checked = st.checkbox(filename, value=True, key=f"doc_{filename}")
                if checked:
                    selected_documents.append(filename)
        else:
            st.caption("No PDFs indexed yet.")

        st.subheader("Chat Settings")
        web_search_enabled = st.toggle(
            "Enable web search",
            value=False,
            help="Uses Tavily only when the toggle is on and a query needs external information.",
        )
        clear_chat = st.button("Clear Chat / Reset Session", use_container_width=True)

        st.subheader("Storage")
        st.caption(f"Uploads: {Path('storage/uploads')}")
        st.caption(f"Notes: {Path('storage/notes')}")

    return {
        "uploaded_files": uploaded_files or [],
        "selected_documents": selected_documents,
        "web_search_enabled": web_search_enabled,
        "clear_chat": clear_chat,
    }
