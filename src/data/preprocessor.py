"""
Text chunking and preprocessing for RAG pipeline.
Supports recursive, semantic, and fixed-size strategies.
"""
from __future__ import annotations


import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    text: str
    chunk_id: str
    doc_id: str
    position: int
    metadata: dict = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        return len(self.text.split())


class TextPreprocessor:
    """Cleans and normalizes text before chunking."""

    @staticmethod
    def clean(text: str) -> str:
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        text = re.sub(r'[^\S\n]+', ' ', text)
        lines = []
        for line in text.split('\n'):
            stripped = line.strip()
            if stripped:
                lines.append(stripped)
            else:
                lines.append('')
        return '\n'.join(lines).strip()


class RecursiveChunker:
    """
    Splits text into chunks by trying progressively smaller separators.
    This keeps paragraphs together when possible, falling back to sentences
    and then words when chunks would be too large.
    """

    SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50,
                 min_chunk_size: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk_document(self, doc) -> list[Chunk]:
        """Split a Document into Chunks."""
        clean_text = TextPreprocessor.clean(doc.content)
        raw_chunks = self._split_recursive(clean_text, self.SEPARATORS)

        merged = self._merge_small_chunks(raw_chunks)

        chunks = []
        for i, text in enumerate(merged):
            chunk = Chunk(
                text=text,
                chunk_id=f"{doc.doc_id}_chunk_{i}",
                doc_id=doc.doc_id,
                position=i,
                metadata={**doc.metadata, "chunk_index": i, "total_chunks": len(merged)},
            )
            chunks.append(chunk)
        return chunks

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            # last resort: hard split
            parts = []
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                part = text[i:i + self.chunk_size]
                if part.strip():
                    parts.append(part.strip())
            return parts

        sep = separators[0]
        splits = text.split(sep)

        results = []
        current = ""

        for piece in splits:
            candidate = (current + sep + piece).strip() if current else piece.strip()

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    results.append(current)
                if len(piece) > self.chunk_size:
                    sub_chunks = self._split_recursive(piece, separators[1:])
                    results.extend(sub_chunks)
                    current = ""
                else:
                    current = piece.strip()

        if current:
            results.append(current)

        return results

    def _merge_small_chunks(self, chunks: list[str]) -> list[str]:
        """Merge chunks that are too small with their neighbors."""
        if not chunks:
            return []

        merged = [chunks[0]]
        for chunk in chunks[1:]:
            if len(merged[-1]) < self.min_chunk_size:
                merged[-1] = merged[-1] + "\n" + chunk
            else:
                merged.append(chunk)

        # handle trailing small chunk
        if len(merged) > 1 and len(merged[-1]) < self.min_chunk_size:
            merged[-2] = merged[-2] + "\n" + merged[-1]
            merged.pop()

        return merged


class SemanticChunker:
    """
    Groups sentences by embedding similarity so each chunk is about
    one coherent topic. Falls back to RecursiveChunker when embeddings
    aren't available.
    """

    def __init__(self, chunk_size: int = 512, similarity_threshold: float = 0.5):
        self.chunk_size = chunk_size
        self.similarity_threshold = similarity_threshold
        self._fallback = RecursiveChunker(chunk_size=chunk_size)

    def chunk_document(self, doc) -> list[Chunk]:
        try:
            return self._semantic_split(doc)
        except Exception:
            return self._fallback.chunk_document(doc)

    def _semantic_split(self, doc) -> list[Chunk]:
        """Split by detecting topic shifts via cosine similarity between sentences."""
        import numpy as np
        from sentence_transformers import SentenceTransformer

        clean_text = TextPreprocessor.clean(doc.content)
        sentences = re.split(r'(?<=[.!?])\s+', clean_text)
        sentences = [s for s in sentences if len(s.strip()) > 20]

        if len(sentences) < 3:
            return self._fallback.chunk_document(doc)

        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(sentences)

        # find breakpoints where topic shifts
        breakpoints = [0]
        for i in range(1, len(embeddings)):
            sim = np.dot(embeddings[i-1], embeddings[i]) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )
            if sim < self.similarity_threshold:
                breakpoints.append(i)
        breakpoints.append(len(sentences))

        chunks = []
        for i in range(len(breakpoints) - 1):
            group = " ".join(sentences[breakpoints[i]:breakpoints[i+1]])
            if group.strip():
                chunk = Chunk(
                    text=group,
                    chunk_id=f"{doc.doc_id}_sem_{i}",
                    doc_id=doc.doc_id,
                    position=i,
                    metadata={**doc.metadata, "chunk_index": i, "strategy": "semantic"},
                )
                chunks.append(chunk)

        return chunks if chunks else self._fallback.chunk_document(doc)


def get_chunker(strategy: str = "recursive", **kwargs):
    """Factory function for chunking strategies."""
    strategies = {
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
        "fixed": lambda **kw: RecursiveChunker(chunk_overlap=0, **kw),
    }
    chunker_cls = strategies.get(strategy, RecursiveChunker)
    return chunker_cls(**kwargs)
