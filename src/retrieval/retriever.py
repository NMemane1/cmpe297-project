"""
Retrieval module with support for basic vector search and cross-encoder reranking.
"""
from __future__ import annotations


from typing import Optional


class Retriever:
    """
    Handles the full retrieval pipeline: embed query -> vector search -> rerank.
    The reranker is optional but significantly improves precision.
    """

    def __init__(self, vector_store, embedding_model,
                 top_k: int = 5, score_threshold: float = 0.3,
                 rerank: bool = True, rerank_top_k: int = 3):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.rerank = rerank
        self.rerank_top_k = rerank_top_k
        self._reranker = None

    def retrieve(self, query: str) -> list[dict]:
        """
        Retrieve relevant chunks for a query.
        Step 1: Embed the query
        Step 2: Vector similarity search
        Step 3: (Optional) Cross-encoder reranking
        """
        query_embedding = self.embedding_model.embed_query(query)

        candidates = self.vector_store.query(
            query_embedding,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )

        if not candidates:
            return []

        if self.rerank and len(candidates) > 1:
            candidates = self._rerank_results(query, candidates)

        return candidates[:self.rerank_top_k]

    def _rerank_results(self, query: str, candidates: list[dict]) -> list[dict]:
        """Rerank candidates using cross-encoder similarity scoring."""
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            pairs = [(query, c["text"]) for c in candidates]
            scores = self._reranker.predict(pairs)

            for candidate, score in zip(candidates, scores):
                candidate["rerank_score"] = round(float(score), 4)

            candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        except ImportError:
            # cross-encoder not available, keep original ordering
            pass

        return candidates

    def retrieve_with_context(self, query: str) -> dict:
        """
        Retrieve chunks and format them into a context string ready
        for the LLM, along with source metadata.
        """
        chunks = self.retrieve(query)

        if not chunks:
            return {
                "context": "",
                "sources": [],
                "num_chunks": 0,
            }

        context_parts = []
        sources = []
        for i, chunk in enumerate(chunks):
            context_parts.append(f"[Source {i+1}] {chunk['text']}")
            sources.append({
                "index": i + 1,
                "score": chunk.get("rerank_score", chunk["score"]),
                "filename": chunk["metadata"].get("filename", "unknown"),
            })

        return {
            "context": "\n\n".join(context_parts),
            "sources": sources,
            "num_chunks": len(chunks),
        }
