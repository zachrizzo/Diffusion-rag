"""Embedding utilities with a lightweight fallback."""
from __future__ import annotations

import hashlib
from typing import Iterable, List

import numpy as np


class Embedder:
    """Wrapper around SentenceTransformers with a deterministic fallback."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", allow_fallback: bool = True) -> None:
        self.model_name = model_name
        self._model = None
        self._dim = 384
        self._using_fallback = False
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(model_name)
            sample = self._model.encode(["probe"], normalize_embeddings=True, show_progress_bar=False)
            self._dim = len(sample[0])
        except Exception as e:
            print(f"DEBUG: Failed to load sentence_transformers: {e}")
            if not allow_fallback:
                raise
            # Small deterministic embedding for offline testability
            self._using_fallback = True
            seed = int(hashlib.sha1(model_name.encode()).hexdigest(), 16) % (2**32)
            rng = np.random.default_rng(seed)
            self._projection = rng.standard_normal((256, self._dim)) * 0.1

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> List[float]:
        if not text:
            return [0.0] * self._dim
        if self._model is not None:
            vec = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
            return vec.astype(np.float32).tolist()
        # Fallback: hashed bag-of-words projected to _dim
        return self._embed_fallback(text)

    def _embed_fallback(self, text: str) -> List[float]:
        """Fallback embedding using hashed bag-of-words."""
        tokens = text.lower().split()
        hashed = np.zeros((256,), dtype=np.float32)
        for tok in tokens:
            h = int(hashlib.sha1(tok.encode("utf-8")).hexdigest(), 16)
            hashed[h % 256] += 1.0
        proj = hashed @ self._projection
        norm = np.linalg.norm(proj)
        if norm == 0:
            return [0.0] * self._dim
        return (proj / norm).astype(np.float32).tolist()

    def embed_many(self, texts: List[str], batch_size: int = 128, show_progress: bool = False) -> List[List[float]]:
        """
        Batch embed multiple texts efficiently.
        
        This is MUCH faster than calling embed() in a loop because it:
        1. Batches GPU/CPU operations
        2. Reduces Python overhead
        """
        if not texts:
            return []
        
        # Filter empty texts and track their positions
        non_empty_indices = []
        non_empty_texts = []
        for i, t in enumerate(texts):
            if t:
                non_empty_indices.append(i)
                non_empty_texts.append(t)
        
        # Initialize result with zeros for empty texts
        results: List[List[float]] = [[0.0] * self._dim for _ in range(len(texts))]
        
        if not non_empty_texts:
            return results
        
        if self._model is not None:
            # Batch encode with SentenceTransformers - this is the key optimization!
            vecs = self._model.encode(
                non_empty_texts,
                normalize_embeddings=True,
                batch_size=batch_size,
                show_progress_bar=show_progress,
            )
            for idx, vec in zip(non_empty_indices, vecs):
                results[idx] = vec.astype(np.float32).tolist()
        else:
            # Fallback: still need to do one-by-one
            for idx, text in zip(non_empty_indices, non_empty_texts):
                results[idx] = self._embed_fallback(text)
        
        return results


def cosine(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


__all__ = ["Embedder", "cosine"]
