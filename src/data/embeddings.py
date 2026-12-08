"""
Embedding generation using sentence-transformers.
Supports batched encoding with progress tracking and caching.
"""
from __future__ import annotations


import os
import json
import hashlib
import numpy as np
from pathlib import Path
from typing import Optional


class EmbeddingModel:
    """
    Wraps sentence-transformers for generating document and query embeddings.
    Includes a simple disk cache so we don't re-embed unchanged documents.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 cache_dir: str = "./data/embedding_cache",
                 batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """Embed a list of texts, using cache when available."""
        cached_results = {}
        texts_to_encode = []
        indices_to_encode = []

        for i, text in enumerate(texts):
            cache_key = self._cache_key(text)
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                cached_results[i] = cached
            else:
                texts_to_encode.append(text)
                indices_to_encode.append(i)

        if texts_to_encode:
            new_embeddings = self.model.encode(
                texts_to_encode,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
            )
            for idx, text, emb in zip(indices_to_encode, texts_to_encode, new_embeddings):
                cached_results[idx] = emb
                self._save_to_cache(self._cache_key(text), emb)

        all_embeddings = np.array([cached_results[i] for i in range(len(texts))])

        cache_hits = len(texts) - len(texts_to_encode)
        if cache_hits > 0:
            print(f"  embeddings: {cache_hits} cached, {len(texts_to_encode)} computed")

        return all_embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        return self.model.encode(
            [query], normalize_embeddings=True
        )[0]

    def _cache_key(self, text: str) -> str:
        content = f"{self.model_name}:{text[:500]}"
        return hashlib.md5(content.encode()).hexdigest()

    def _load_from_cache(self, key: str) -> Optional[np.ndarray]:
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            return np.load(path)
        return None

    def _save_to_cache(self, key: str, embedding: np.ndarray):
        path = self.cache_dir / f"{key}.npy"
        np.save(path, embedding)
