"""Entropy-Guided Diffusion RAG with Neural Evidence Packs (NEPs).

This package exposes a production-grade prototype that follows the EGD-RAG
specification described in the repository docs. The public surface area is kept
small: import ``NEPStore`` for persistence and ``NEPSummarizer`` for ingestion.
The LangGraph entrypoint is ``create_graph``.
"""

from .config import EGDConfig, get_default_config
from .models import NEP, Entity, Citation, NEPRetrieval, NEPIngestResult, compute_nep_hash
from .llm_generator import LLMNEPGenerator
from .store import NEPStore
from .summarizer import NEPSummarizer
from .graph import create_graph  # for LangGraph studio wiring
from .retrieval import entropy_guided_retrieval

__all__ = [
    "EGDConfig",
    "get_default_config",
    "NEP",
    "Entity",
    "Citation",
    "NEPRetrieval",
    "NEPIngestResult",
    "compute_nep_hash",
    "LLMNEPGenerator",
    "NEPStore",
    "NEPSummarizer",
    "create_graph",
    "entropy_guided_retrieval",
]
