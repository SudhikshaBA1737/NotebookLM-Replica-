from __future__ import annotations

from pathlib import Path

import streamlit as st
from langchain_ollama import ChatOllama

from components.chat import render_chat_history, render_chat_input
from components.notes import render_notes_panel
from components.sidebar import render_sidebar
from config import NOTES_DIR, SETTINGS, UPLOAD_DIR, ensure_directories
from core.agents import build_note_markdown, save_note_file
from core.document_processor import DocumentProcessor
from core.graph import NotebookGraph
from core.rag_chain import RAGChain
from core.vector_store import VectorStoreManager
from utils.helpers import safe_filename


st.set_page_config(page_title="NotebookLM", layout="wide")


def initialize_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Upload one or more PDFs, select the documents you want to search, and start chatting.",
            }
        ]
    if "last_answer" not in st.session_state:
        st.session_state.last_answer = ""
    if "last_question" not in st.session_state:
        st.session_state.last_question = ""


def build_chat_history(messages: list[dict], max_messages: int = 4) -> str:
    relevant_messages = messages[-max_messages:]
    lines: list[str] = []
    for message in relevant_messages:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)


def handle_uploads(uploaded_files, processor: DocumentProcessor, vector_store: VectorStoreManager) -> None:
    for uploaded_file in uploaded_files:
        target_path = UPLOAD_DIR / safe_filename(uploaded_file.name)
        if target_path.exists():
            continue
        with st.spinner(f"Processing {uploaded_file.name}..."):
            try:
                saved_path = processor.save_upload(uploaded_file.name, uploaded_file.getvalue(), UPLOAD_DIR)
                chunks = processor.process_pdf(saved_path)
                vector_store.add_documents(chunks)
                st.success(f"Indexed {uploaded_file.name} with {len(chunks)} chunks.")
            except Exception as exc:
                st.error(f"Could not process {uploaded_file.name}: {exc}")


def save_current_answer(llm: ChatOllama) -> None:
    if not st.session_state.last_answer:
        st.warning("No assistant response is available to save yet.")
        return
    markdown_text = build_note_markdown(
        llm,
        st.session_state.last_question,
        st.session_state.last_answer,
    )
    note_path = save_note_file(markdown_text, st.session_state.last_question)
    st.success(f"Saved note to {note_path.name}")


def main() -> None:
    ensure_directories()
    initialize_state()

    processor = DocumentProcessor()
    vector_store = VectorStoreManager()
    rag_graph = NotebookGraph(rag_chain=RAGChain(vector_store))
    llm = ChatOllama(model=SETTINGS.llm_model, base_url=SETTINGS.ollama_base_url, temperature=0.1)

    st.title("NotebookLM")
    st.caption("Streamlit + Ollama + LangChain + LangGraph + ChromaDB")

    available_documents = vector_store.list_documents()
    sidebar_state = render_sidebar(available_documents)

    if sidebar_state["clear_chat"]:
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.last_answer = ""
        st.session_state.last_question = ""
        st.rerun()

    handle_uploads(sidebar_state["uploaded_files"], processor, vector_store)
    available_documents = vector_store.list_documents()
    selected_documents = sidebar_state["selected_documents"] or available_documents

    main_col, notes_col = st.columns([2.4, 1.1], gap="large")

    with main_col:
        render_chat_history(st.session_state.messages)

        action_col, graph_col = st.columns([1, 1])
        with action_col:
            if st.button("Save Latest Answer As Note", use_container_width=True):
                save_current_answer(llm)
        with graph_col:
            with st.popover("View LangGraph Diagram", use_container_width=True):
                st.code(rag_graph.mermaid(), language="mermaid")

        prompt = render_chat_input()
        if prompt:
            chat_history = build_chat_history(st.session_state.messages)
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.last_question = prompt

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking through your documents..."):
                    try:
                        result = rag_graph.invoke(
                            question=prompt,
                            selected_documents=selected_documents,
                            web_search_enabled=sidebar_state["web_search_enabled"],
                            chat_history=chat_history,
                        )
                        answer = result.get("answer") or "I could not generate a response."
                        if result.get("note_path"):
                            answer = f"{answer}\n\nNote saved to: `{Path(result['note_path']).name}`"
                    except Exception as exc:
                        answer = f"Something went wrong while generating the response: {exc}"
                st.markdown(answer)

            st.session_state.last_answer = answer
            st.session_state.messages.append({"role": "assistant", "content": answer})

    with notes_col:
        render_notes_panel(NOTES_DIR)


if __name__ == "__main__":
    main()
