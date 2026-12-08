"""
ChromaDB vector store for document chunk storage and similarity search.
"""
from __future__ import annotations


from pathlib import Path
from typing import Optional
import chromadb
from chromadb.config import Settings


class VectorStore:
    """
    Manages a ChromaDB collection for storing and querying document embeddings.
    Supports both persistent (disk) and ephemeral (in-memory) modes.
    """

    def __init__(self, collection_name: str = "agentrag_docs",
                 persist_dir: str = "./data/vectordb",
                 distance_metric: str = "cosine"):
        self.collection_name = collection_name
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": distance_metric},
        )
        print(f"Vector store ready: {self._collection.count()} chunks indexed")

    @property
    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks, embeddings):
        """Add document chunks with their embeddings to the store."""
        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {k: str(v) for k, v in c.metadata.items()}
            for c in chunks
        ]

        # chromadb has a batch limit, so we chunk the inserts
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            self._collection.add(
                ids=ids[i:end],
                documents=documents[i:end],
                embeddings=embeddings[i:end].tolist(),
                metadatas=metadatas[i:end],
            )

        print(f"  indexed {len(chunks)} chunks (total: {self.count})")

    def query(self, query_embedding, top_k: int = 5,
              score_threshold: float = 0.0) -> list[dict]:
        """
        Find the most similar chunks to a query embedding.
        Returns list of dicts with text, score, and metadata.
        """
        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count) if self.count > 0 else 1,
            include=["documents", "distances", "metadatas"],
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        hits = []
        for doc, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # chromadb returns distance, we convert to similarity
            score = 1.0 - dist if dist <= 1.0 else 1.0 / (1.0 + dist)
            if score >= score_threshold:
                hits.append({
                    "text": doc,
                    "score": round(score, 4),
                    "metadata": meta,
                })

        return hits

    def clear(self):
        """Remove all chunks from the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name
        )
        print("Vector store cleared")

    def get_stats(self) -> dict:
        """Return basic stats about the vector store."""
        return {
            "collection": self.collection_name,
            "total_chunks": self.count,
            "persist_dir": str(self.persist_dir),
        }
