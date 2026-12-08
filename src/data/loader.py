"""
Document loader supporting PDF, DOCX, TXT, and Markdown files.
Handles both single files and directories of documents.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Document:
    content: str
    metadata: dict = field(default_factory=dict)
    doc_id: str = ""

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = f"doc_{hash(self.content[:200])}"


class DocumentLoader:
    """Loads documents from various file formats into a unified structure."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".html"}

    def __init__(self, source_dir: str = "./data/sample"):
        self.source_dir = Path(source_dir)
        self._loaders = {
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md": self._load_text,
            ".docx": self._load_docx,
            ".html": self._load_html,
        }

    def load_all(self) -> list[Document]:
        """Load every supported file from the source directory."""
        documents = []
        if not self.source_dir.exists():
            print(f"[warn] Source directory {self.source_dir} not found, skipping")
            return documents

        for filepath in sorted(self.source_dir.rglob("*")):
            if filepath.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self.load_file(filepath)
                    if doc and doc.content.strip():
                        documents.append(doc)
                        print(f"  loaded: {filepath.name} ({len(doc.content)} chars)")
                except Exception as e:
                    print(f"  [error] failed to load {filepath.name}: {e}")

        print(f"\nLoaded {len(documents)} documents total")
        return documents

    def load_file(self, filepath: Union[str, Path]) -> Optional[Document]:
        """Load a single file and return a Document."""
        filepath = Path(filepath)
        ext = filepath.suffix.lower()

        if ext not in self._loaders:
            return None

        content = self._loaders[ext](filepath)
        if not content:
            return None

        metadata = {
            "source": str(filepath),
            "filename": filepath.name,
            "extension": ext,
            "size_bytes": filepath.stat().st_size,
            "loaded_at": datetime.now().isoformat(),
        }

        return Document(content=content, metadata=metadata)

    def _load_pdf(self, filepath: Path) -> str:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(filepath))
            pages = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    pages.append(f"[Page {i+1}]\n{text}")
            return "\n\n".join(pages)
        except ImportError:
            print("  [warn] pypdf not installed, skipping PDF")
            return ""

    def _load_text(self, filepath: Path) -> str:
        return filepath.read_text(encoding="utf-8", errors="replace")

    def _load_docx(self, filepath: Path) -> str:
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(str(filepath))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            print("  [warn] python-docx not installed, skipping DOCX")
            return ""

    def _load_html(self, filepath: Path) -> str:
        try:
            from bs4 import BeautifulSoup
            raw = filepath.read_text(encoding="utf-8", errors="replace")
            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            return soup.get_text(separator="\n", strip=True)
        except ImportError:
            print("  [warn] beautifulsoup4 not installed, skipping HTML")
            return ""
