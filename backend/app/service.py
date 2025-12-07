"""FastAPI-facing orchestration for EGD-RAG with NEPs."""
from __future__ import annotations

from typing import List, Optional

from nep_memory import (
    EGDConfig,
    NEPIngestResult,
    NEPRetrieval,
    NEPStore,
    NEPSummarizer,
)
from nep_memory.llm_generator import LLMNEPGenerator
from nep_memory.graph import create_graph  # noqa: F401  # exported for LangGraph
from nep_memory.models import Citation


class EGDRAGService:
    def __init__(self, config: Optional[EGDConfig] = None, llm=None) -> None:
        self.store = NEPStore()
        self.config = config
        generator = LLMNEPGenerator(llm, embedder=self.store.embedder) if llm is not None else None
        self.summarizer = NEPSummarizer(self.store, nep_generator=generator)

    # ------------------------------------------------------------------ #
    def ingest(self, *, user_id: str, text: str, citations: Optional[List[Citation]] = None) -> NEPIngestResult:
        return self.summarizer.ingest(user_id=user_id, text=text, citations=citations)

    def retrieve(self, *, user_id: str, query: str, top_m: int = 8) -> List[NEPRetrieval]:
        # Retrieval now flows through the graph; keep this placeholder for API compatibility.
        from nep_memory.retrieval import entropy_guided_retrieval  # type: ignore

        return entropy_guided_retrieval(store=self.store, user_id=user_id, query=query, top_m=top_m, config=self.config)

    def list_neps(self, *, user_id: Optional[str] = None):
        rows = self.store.list_by_user(user_id) if user_id else self.store.list_recent()
        return [nep.model_dump(mode="json") for nep in rows]

    def reset(self) -> int:
        return self.store.reset()

    def prune(self, threshold: float = 0.1) -> int:
        return self.store.prune_by_decay(threshold=threshold)
