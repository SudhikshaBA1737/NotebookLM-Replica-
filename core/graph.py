from __future__ import annotations

from typing import Literal, TypedDict

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from config import SETTINGS
from core.agents import build_note_markdown, save_note_file
from core.prompts import ANSWER_PROMPT, CLASSIFIER_PROMPT, STANDALONE_QUESTION_PROMPT
from core.rag_chain import RAGChain


class GraphState(TypedDict, total=False):
    question: str
    standalone_question: str
    chat_history: str
    selected_documents: list[str]
    web_search_enabled: bool
    intent: str
    document_context: str
    citations: list[str]
    web_context: str
    answer: str
    note_requested: bool
    note_path: str


class NotebookGraph:
    def __init__(self, rag_chain: RAGChain) -> None:
        self.rag_chain = rag_chain
        self.llm = ChatOllama(
            model=SETTINGS.llm_model,
            base_url=SETTINGS.ollama_base_url,
            temperature=0.1,
        )
        self.graph = self._build_graph()

    def classify_intent(self, state: GraphState) -> GraphState:
        question = state["question"]
        lowered = question.lower()

        heuristic: str | None = None
        if any(keyword in lowered for keyword in ["save note", "save this", "note this", "summarize into notes"]):
            heuristic = "document_qa"
        elif any(keyword in lowered for keyword in ["latest", "current", "today", "recent", "news", "web"]):
            heuristic = "web_search" if state.get("web_search_enabled") else "document_qa"
        elif state.get("web_search_enabled") and any(keyword in lowered for keyword in ["compare", "outside", "internet"]):
            heuristic = "hybrid"

        if heuristic:
            return {"intent": heuristic, "note_requested": "save" in lowered and "note" in lowered}

        prompt = CLASSIFIER_PROMPT.format(
            question=question,
            selected_documents=", ".join(state.get("selected_documents", [])) or "None",
            web_search_enabled=state.get("web_search_enabled", False),
        )
        label = str(self.llm.invoke(prompt).content).strip().lower()
        if label not in {"save_note", "web_search", "document_qa", "hybrid"}:
            label = "document_qa"
        return {
            "intent": "document_qa" if label == "save_note" else label,
            "note_requested": label == "save_note",
        }

    def rewrite_question(self, state: GraphState) -> GraphState:
        chat_history = state.get("chat_history", "")
        question = state["question"]
        if not chat_history.strip():
            return {"standalone_question": question}

        prompt = STANDALONE_QUESTION_PROMPT.format(
            chat_history=chat_history,
            question=question,
        )
        rewritten = str(self.llm.invoke(prompt).content).strip()
        return {"standalone_question": rewritten or question}

    def retrieve_documents(self, state: GraphState) -> GraphState:
        result = self.rag_chain.retrieve(
            query=state.get("standalone_question") or state["question"],
            selected_documents=state.get("selected_documents", []),
        )
        return {
            "document_context": result.context,
            "citations": result.citations,
        }

    def web_search(self, state: GraphState) -> GraphState:
        if not state.get("web_search_enabled") or not SETTINGS.tavily_api_key:
            return {"web_context": "Web search disabled or Tavily API key missing."}

        tool = TavilySearchResults(max_results=3)
        result = tool.invoke({"query": state.get("standalone_question") or state["question"]})
        return {"web_context": str(result)}

    def generate_response(self, state: GraphState) -> GraphState:
        prompt = ANSWER_PROMPT.format(
            chat_history=state.get("chat_history", "No prior chat history."),
            question=state.get("standalone_question") or state["question"],
            document_context=state.get("document_context", "No document context."),
            web_context=state.get("web_context", "No web context."),
            citations=", ".join(state.get("citations", [])) or "No citations available",
        )
        answer = str(self.llm.invoke(prompt).content).strip()

        citations = state.get("citations", [])
        if citations and "Sources:" not in answer:
            answer = f"{answer}\n\nSources:\n- " + "\n- ".join(citations)
        return {"answer": answer}

    def save_note(self, state: GraphState) -> GraphState:
        answer = state.get("answer", "")
        if not answer:
            answer = "No answer was generated yet, so there was nothing to save."
        markdown_text = build_note_markdown(self.llm, state["question"], answer)
        note_path = save_note_file(markdown_text=markdown_text, question=state["question"])
        return {"note_path": str(note_path)}

    def route_after_classification(self, state: GraphState) -> Literal["rewrite_question"]:
        return "rewrite_question"

    def route_after_retrieval(self, state: GraphState) -> Literal["web_search", "generate_response"]:
        if state.get("intent") in {"web_search", "hybrid"} and state.get("web_search_enabled"):
            return "web_search"
        return "generate_response"

    def route_after_generation(self, state: GraphState) -> Literal["save_note", "__end__"]:
        if state.get("note_requested"):
            return "save_note"
        return "__end__"

    def _build_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("classify_intent", self.classify_intent)
        workflow.add_node("rewrite_question", self.rewrite_question)
        workflow.add_node("retrieve_documents", self.retrieve_documents)
        workflow.add_node("web_search", self.web_search)
        workflow.add_node("generate_response", self.generate_response)
        workflow.add_node("save_note", self.save_note)

        workflow.add_edge(START, "classify_intent")
        workflow.add_conditional_edges(
            "classify_intent",
            self.route_after_classification,
            {
                "rewrite_question": "rewrite_question",
            },
        )
        workflow.add_edge("rewrite_question", "retrieve_documents")
        workflow.add_conditional_edges(
            "retrieve_documents",
            self.route_after_retrieval,
            {
                "web_search": "web_search",
                "generate_response": "generate_response",
            },
        )
        workflow.add_edge("web_search", "generate_response")
        workflow.add_conditional_edges(
            "generate_response",
            self.route_after_generation,
            {
                "save_note": "save_note",
                "__end__": END,
            },
        )
        workflow.add_edge("save_note", END)
        return workflow.compile()

    def invoke(
        self,
        question: str,
        selected_documents: list[str],
        web_search_enabled: bool,
        chat_history: str = "",
    ) -> GraphState:
        return self.graph.invoke(
            {
                "question": question,
                "selected_documents": selected_documents,
                "web_search_enabled": web_search_enabled,
                "chat_history": chat_history,
            }
        )

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
