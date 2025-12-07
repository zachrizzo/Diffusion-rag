"""LLM-based NEP generation helper.

The generator prompts an LLM to return full NEP JSON objects (canonical_text,
sentiment, decay_rate, category, topics, entities, facets). The summarizer can
use this to bypass heuristics and let the LLM make the "worth remembering"
decision upstream in the LangGraph flow.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate

from .embeddings import NEPEmbedder
from .models import Citation, Entity, NEP, Sentiment


class LLMNEPGenerator:
    """Lightweight wrapper to turn LLM output into NEP objects."""

    def __init__(self, llm, embedder: Optional[NEPEmbedder] = None) -> None:
        self.llm = llm
        self.embedder = embedder or NEPEmbedder()
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You create Neural Evidence Packs (NEPs). Return ONLY JSON array, no prose. "
                        "Each NEP is a short fact with one primary entity. Fields: "
                        "canonical_text (1-2 sentences), sentiment (pos|neu|neg), memory_category "
                        "(person_name|person_profile|preference|pet_profile|task|event|project_fact|definition|bug|location_profile|travel_event|misc), "
                        "topics (keywords), entities ([{'label','type','role'}]), facets (key-values), decay_rate (float; slow core 1e-8, temp 1e-6). "
                        "Split independent facts into separate NEPs. If nothing is worth remembering, return []."
                    ),
                ),
                (
                    "human",
                    "User ID: {user_id}\nText: {text}\nCitations: {citations}\nReturn JSON array of NEPs.",
                ),
            ]
        )

    # ------------------------------------------------------------------ #
    def generate(
        self,
        *,
        user_id: str,
        text: str,
        citations: List[Citation],
    ) -> List[NEP]:
        if not text.strip():
            return []

        msg = self.prompt.format_messages(user_id=user_id, text=text, citations=[c.model_dump() for c in citations])
        try:
            resp = self.llm.invoke(msg)
            raw = getattr(resp, "content", None) or str(resp)
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(f"LLM NEP generation failed: {exc}") from exc

        payload = raw
        if "```json" in payload:
            payload = payload.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in payload:
            payload = payload.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Failed to parse NEP JSON: {exc}") from exc

        now = datetime.now(timezone.utc)
        neps: List[NEP] = []
        for item in data or []:
            canonical_text = item.get("canonical_text", "").strip()
            if not canonical_text:
                continue
            sentiment: Sentiment = item.get("sentiment", "neu")
            category = item.get("memory_category", "misc")
            topics = item.get("topics", []) or []
            facets = item.get("facets", {}) or {}
            decay_rate = float(item.get("decay_rate", 5e-7))
            entities_payload = item.get("entities", []) or []
            entities: List[Entity] = []
            for ent in entities_payload:
                entities.append(
                    Entity(
                        label=ent.get("label", ""),
                        type=ent.get("type", "other"),
                        role=ent.get("role", "other"),
                        subtype=ent.get("subtype"),
                    )
                )
            vector = self.embedder.embed(canonical_text)
            nep = NEP(
                user_id=user_id,
                nep_hash="",
                timestamp=now,
                last_accessed=now,
                decay_rate=decay_rate,
                sentiment=sentiment,
                memory_category=category,
                topics=topics,
                entities=entities,
                facets=facets,
                citations=citations,
                canonical_text=canonical_text if canonical_text.endswith(".") else f"{canonical_text}.",
                embedding_model=self.embedder.model_name if hasattr(self.embedder, "model_name") else "hash-embed",
                meta={},
                vector=vector,
            )
            neps.append(nep)
        return neps


__all__ = ["LLMNEPGenerator"]
