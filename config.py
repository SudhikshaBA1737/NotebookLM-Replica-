from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
CHROMA_DIR = STORAGE_DIR / "chroma_db"
NOTES_DIR = STORAGE_DIR / "notes"


@dataclass(frozen=True)
class Settings:
    app_name: str = "NotebookLM"
    llm_model: str = "llama3.2:3b"
    embedding_model: str = "nomic-embed-text"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 4
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")


SETTINGS = Settings()


def ensure_directories() -> None:
    for directory in (UPLOAD_DIR, CHROMA_DIR, NOTES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
