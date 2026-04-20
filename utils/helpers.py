from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable


def current_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_filename(name: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in name)


def read_text_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def combine_markdown_files(files: Iterable[Path]) -> str:
    sections: list[str] = []
    for file_path in sorted(files):
        sections.append(file_path.read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(sections)
