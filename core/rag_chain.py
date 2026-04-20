from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from config import SETTINGS
from core.vector_store import VectorStoreManager


@dataclass
class RAGResult:
    documents: list[Document]
    context: str
    citations: list[str]


class RAGChain:
    def __init__(self, vector_store: VectorStoreManager) -> None:
        self.vector_store = vector_store

    def retrieve(self, query: str, selected_documents: list[str]) -> RAGResult:
        docs = self.vector_store.similarity_search(
            query=query,
            selected_documents=selected_documents,
            k=SETTINGS.retrieval_k,
        )
        citations = self._build_citations(docs)
        context_parts = []
        for doc in docs:
            citation = f"{doc.metadata['filename']} - page {doc.metadata['page_number']}"
            context_parts.append(f"[{citation}]\n{doc.page_content}")
        return RAGResult(
            documents=docs,
            context="\n\n".join(context_parts) if context_parts else "No matching document context found.",
            citations=citations,
        )

    @staticmethod
    def _build_citations(documents: list[Document]) -> list[str]:
        seen: set[str] = set()
        citations: list[str] = []
        for doc in documents:
            citation = f"{doc.metadata['filename']} - page {doc.metadata['page_number']}"
            if citation not in seen:
                seen.add(citation)
                citations.append(citation)
        return citations
