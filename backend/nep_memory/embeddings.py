"""Embedding utilities with a lightweight fallback."""
from __future__ import annotations

import hashlib
from typing import Iterable, List, Optional

import numpy as np


class NEPEmbedder:
    """Wrapper around SentenceTransformers with a deterministic fallback."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", allow_fallback: bool = True) -> None:
        self.model_name = model_name
        self._model = None
        self._dim = 384
        self._using_fallback = False
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(model_name)
            sample = self._model.encode(["probe"], normalize_embeddings=True)
            self._dim = len(sample[0])
        except Exception:
            if not allow_fallback:
                raise
            # Small deterministic embedding for offline testability
            self._using_fallback = True
            seed = int(hashlib.sha1(model_name.encode()).hexdigest(), 16) % (2**32)
            rng = np.random.default_rng(seed)
            self._projection = rng.standard_normal((self._dim, 256)) * 0.1

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> List[float]:
        if not text:
            return [0.0] * self._dim
        if self._model is not None:
            vec = self._model.encode([text], normalize_embeddings=True)[0]
            return vec.astype(np.float32).tolist()
        # Fallback: hashed bag-of-words projected to _dim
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

    def embed_many(self, texts: Iterable[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]


def cosine(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


__all__ = ["NEPEmbedder", "cosine"]
