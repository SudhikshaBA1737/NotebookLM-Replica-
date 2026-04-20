from __future__ import annotations

from typing import Iterable

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import CHROMA_DIR, SETTINGS


class VectorStoreManager:
    def __init__(self) -> None:
        self.embeddings = OllamaEmbeddings(
            model=SETTINGS.embedding_model,
            base_url=SETTINGS.ollama_base_url,
        )
        self.collection_name = "notebook_lm_documents"
        self.client_settings = ChromaSettings(anonymized_telemetry=False)

    def get_store(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(CHROMA_DIR),
            client_settings=self.client_settings,
        )

    def add_documents(self, documents: Iterable[Document]) -> None:
        docs = list(documents)
        if not docs:
            return
        store = self.get_store()
        ids = [
            f"{doc.metadata['filename']}-p{doc.metadata['page_number']}-c{index}"
            for index, doc in enumerate(docs)
        ]
        store.add_documents(documents=docs, ids=ids)

    def similarity_search(self, query: str, selected_documents: list[str], k: int) -> list[Document]:
        store = self.get_store()
        search_kwargs: dict = {"k": k}
        if selected_documents:
            search_kwargs["filter"] = {"filename": {"$in": selected_documents}}
        try:
            return store.similarity_search(query, **search_kwargs)
        except Exception:
            return []

    def list_documents(self) -> list[str]:
        store = self.get_store()
        try:
            payload = store.get(include=["metadatas"])
        except Exception:
            return []
        filenames = {
            metadata.get("filename", "")
            for metadata in payload.get("metadatas", [])
            if metadata and metadata.get("filename")
        }
        return sorted(filenames)
