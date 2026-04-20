from __future__ import annotations

from datetime import datetime
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from config import SETTINGS
from utils.helpers import safe_filename


class DocumentProcessor:
    def __init__(self) -> None:
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=SETTINGS.chunk_size,
            chunk_overlap=SETTINGS.chunk_overlap,
        )

    def save_upload(self, file_name: str, data: bytes, upload_dir: Path) -> Path:
        file_path = upload_dir / safe_filename(file_name)
        file_path.write_bytes(data)
        return file_path

    def process_pdf(self, file_path: Path) -> list[Document]:
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()
        upload_date = datetime.now().strftime("%Y-%m-%d")

        enriched_pages: list[Document] = []
        for page in pages:
            page.metadata = {
                "filename": file_path.name,
                "page_number": int(page.metadata.get("page", 0)) + 1,
                "upload_date": upload_date,
                "source": str(file_path),
            }
            enriched_pages.append(page)

        return self.text_splitter.split_documents(enriched_pages)
