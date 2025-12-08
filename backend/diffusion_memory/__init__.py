"""
Diffusion Memory - Entropy-Guided Probability-Field Retrieval

A novel retrieval system that uses entropy-guided probability diffusion
for memory retrieval with user context personalization.
"""

from .config import EGDConfig, get_default_config
from .embeddings import Embedder, cosine
from .models import MemoryItem, MemoryRetrieval
from .retrieval import entropy_guided_retrieval
from .store import MemoryStore

__all__ = [
    "EGDConfig",
    "get_default_config",
    "Embedder",
    "cosine",
    "MemoryItem",
    "MemoryRetrieval",
    "MemoryStore",
    "entropy_guided_retrieval",
]
