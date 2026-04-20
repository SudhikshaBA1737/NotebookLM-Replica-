from __future__ import annotations

from pathlib import Path

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_ollama import ChatOllama

from config import NOTES_DIR, SETTINGS
from core.prompts import NOTE_PROMPT, REACT_PREFIX, REACT_SUFFIX
from core.rag_chain import RAGChain
from utils.helpers import current_timestamp, safe_filename


def build_note_markdown(llm: ChatOllama, question: str, answer: str) -> str:
    prompt = NOTE_PROMPT.format(question=question, answer=answer)
    note_body = llm.invoke(prompt).content
    return str(note_body).strip()


def save_note_file(markdown_text: str, question: str, notes_dir: Path = NOTES_DIR) -> Path:
    stem = safe_filename(question[:50].strip() or "note")
    timestamp = current_timestamp().replace(":", "-").replace(" ", "_")
    note_path = notes_dir / f"{timestamp}_{stem}.md"
    note_path.write_text(markdown_text, encoding="utf-8")
    return note_path


def build_tools(
    llm: ChatOllama,
    rag_chain: RAGChain,
    selected_documents: list[str],
    web_search_enabled: bool,
) -> list[Tool]:
    def document_search(query: str) -> str:
        result = rag_chain.retrieve(query=query, selected_documents=selected_documents)
        if not result.documents:
            return "No relevant content found in the selected PDFs."
        return f"{result.context}\n\nCitations: {', '.join(result.citations)}"

    def save_note(answer_text: str) -> str:
        markdown_text = build_note_markdown(llm, "Saved from agent tool", answer_text)
        note_path = save_note_file(markdown_text=markdown_text, question=answer_text)
        return f"Saved note to {note_path.name}"

    tools: list[Tool] = [
        Tool(
            name="document_search",
            description="Search uploaded PDF documents and return relevant chunks with citations.",
            func=document_search,
        ),
        Tool(
            name="save_note",
            description="Save the current answer as a markdown study note.",
            func=save_note,
        ),
    ]

    if web_search_enabled and SETTINGS.tavily_api_key:
        tavily_tool = TavilySearchResults(max_results=3)
        tools.append(
            Tool(
                name="web_search",
                description="Search the web for current or external information.",
                func=tavily_tool.run,
            )
        )

    return tools


def build_react_agent_executor(
    llm: ChatOllama,
    rag_chain: RAGChain,
    selected_documents: list[str],
    web_search_enabled: bool,
) -> AgentExecutor:
    tools = build_tools(llm, rag_chain, selected_documents, web_search_enabled)
    prompt = PromptTemplate.from_template(
        "\n\n".join(
            [
                REACT_PREFIX,
                "Tools:\n{tools}",
                REACT_SUFFIX,
            ]
        )
    )
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=4,
    )
