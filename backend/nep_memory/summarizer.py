"""LLM-lite NEP creation and update logic."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import List, Optional

from .embeddings import NEPEmbedder
from .llm_generator import LLMNEPGenerator
from .models import Citation, Entity, MemoryCategory, NEP, NEPIngestResult, Sentiment, compute_nep_hash
from .store import NEPStore


class NEPSummarizer:
    """Applies regex + similarity rules to create or update NEPs."""

    _PERMANENT_PATTERNS = re.compile(r"\b(i\s+live\s+in|moved\s+to|my\s+home\s+is)\b", re.IGNORECASE)
    _TEMPORARY_PATTERNS = re.compile(r"\b(i\s+am\s+in|currently\s+in|visiting|traveling\s+in)\b", re.IGNORECASE)

    def __init__(
        self,
        store: NEPStore,
        embedder: Optional[NEPEmbedder] = None,
        nep_generator: Optional[LLMNEPGenerator] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder or store.embedder
        self.nep_generator = nep_generator

    # ------------------------------------------------------------------ #
    def ingest(
        self,
        *,
        user_id: str,
        text: str,
        citations: Optional[List[Citation]] = None,
    ) -> NEPIngestResult:
        result = NEPIngestResult()
        if not text:
            return result
        # LLM-driven NEP generation path: assumes caller already decided memorization.
        if self.nep_generator is not None:
            generated = self.nep_generator.generate(user_id=user_id, text=text, citations=citations or [])
            return self._upsert_generated(user_id=user_id, neps=generated)

        sentences = self._split_into_facts(text)
        for fact in sentences:
            sentiment = self._detect_sentiment(fact)
            category, facets, entities, decay_rate, is_permanent = self._classify_fact(fact)
            topics = self._extract_topics(fact)
            now = datetime.now(timezone.utc)
            vector = self.embedder.embed(fact)
            candidate_hits = self.store.search(
                user_id=user_id,
                query_vector=vector,
                top_k=3,
                category=category,
            )

            def _archive_conflict(nep: NEP) -> NEP:
                archived = NEP(
                    **nep.model_dump(),
                    id=f"{nep.id}-archived",
                    decay_rate=max(nep.decay_rate, 1e-6),
                    nep_hash=nep.nep_hash,
                    timestamp=now,
                    last_accessed=now,
                    meta={**nep.meta, "deprecated": nep.id},
                )
                archived.vector = nep.vector
                self.store.upsert(archived)
                return archived

            target_nep = candidate_hits[0][0] if candidate_hits else None
            similarity = candidate_hits[0][1] if candidate_hits else 0.0
            should_update = is_permanent and similarity >= 0.7 and target_nep is not None

            nep_id = target_nep.id if should_update and target_nep else f"nep-{now.timestamp()}"
            new_nep = NEP(
                id=nep_id,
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
                citations=citations or [],
                canonical_text=self._canonicalize_text(fact),
                embedding_model=self.embedder.model_name if hasattr(self.embedder, "model_name") else "hash-embed",
                meta={},
                vector=vector,
            )

            if should_update and target_nep:
                # Preserve history of the superseded NEP
                new_nep.meta["history"] = f"Prev: {target_nep.canonical_text} (updated {now.date()})"
                archived = _archive_conflict(target_nep)
                result.archived.append(archived)

            new_nep.nep_hash = compute_nep_hash(
                canonical_text=new_nep.canonical_text,
                memory_category=new_nep.memory_category,
                topics=new_nep.topics,
                entities=new_nep.entities,
            )
            stored = self.store.upsert(new_nep)
            if should_update:
                result.updated.append(stored)
            else:
                result.created.append(stored)
        return result

    # ------------------------------------------------------------------ #
    def _upsert_generated(self, *, user_id: str, neps: List[NEP]) -> NEPIngestResult:
        result = NEPIngestResult()
        for nep in neps:
            # Apply conflict/update logic even for LLM-generated NEPs
            vector = nep.vector or self.embedder.embed(nep.canonical_text)
            candidate_hits = self.store.search(
                user_id=user_id,
                query_vector=vector,
                top_k=3,
                category=nep.memory_category,
            )
            target_nep = candidate_hits[0][0] if candidate_hits else None
            similarity = candidate_hits[0][1] if candidate_hits else 0.0
            should_update = similarity >= 0.7 and target_nep is not None and nep.decay_rate <= 1e-7

            if should_update and target_nep:
                nep.id = target_nep.id
                nep.meta["history"] = f"Prev: {target_nep.canonical_text} (updated {nep.timestamp.date()})"
                archived = NEP(
                    **target_nep.model_dump(),
                    id=f"{target_nep.id}-archived",
                    decay_rate=max(target_nep.decay_rate, 1e-6),
                    timestamp=nep.timestamp,
                    last_accessed=nep.timestamp,
                    meta={**target_nep.meta, "deprecated": target_nep.id},
                )
                archived.vector = target_nep.vector
                self.store.upsert(archived)
                result.archived.append(archived)

            nep.nep_hash = compute_nep_hash(
                canonical_text=nep.canonical_text,
                memory_category=nep.memory_category,
                topics=nep.topics,
                entities=nep.entities,
            )
            nep.vector = vector
            stored = self.store.upsert(nep)
            if should_update:
                result.updated.append(stored)
            else:
                result.created.append(stored)
        return result

    # ------------------------------------------------------------------ #
    def _split_into_facts(self, text: str) -> List[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        fragments = re.split(r"[.!?]\s+", cleaned)
        return [frag.strip() for frag in fragments if frag.strip()]

    def _detect_sentiment(self, text: str) -> Sentiment:
        text_low = text.lower()
        pos_words = ["love", "great", "excited", "happy", "glad"]
        neg_words = ["hate", "bad", "sad", "upset", "frustrated", "angry"]
        if any(word in text_low for word in pos_words):
            return "pos"
        if any(word in text_low for word in neg_words):
            return "neg"
        return "neu"

    def _classify_fact(
        self,
        fact: str,
    ) -> tuple[MemoryCategory, dict, List[Entity], float, bool]:
        fact_low = fact.lower()
        facets = {}
        entities: List[Entity] = []
        is_permanent = False
        decay_rate = 1e-8
        category: MemoryCategory = "misc"

        match_location = re.search(r"in\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)", fact)

        if self._PERMANENT_PATTERNS.search(fact_low):
            is_permanent = True
            category = "location_profile"
            decay_rate = 1e-8
            if match_location:
                location = match_location.group(1)
                entities.append(Entity(label=location, type="location", role="subject"))
                facets["residence"] = location
        elif self._TEMPORARY_PATTERNS.search(fact_low):
            is_permanent = False
            category = "travel_event"
            decay_rate = 1e-6
            facets["duration"] = "temporary"
            if match_location:
                location = match_location.group(1)
                entities.append(Entity(label=location, type="location", role="time"))
        elif "name is" in fact_low or fact_low.startswith("i am "):
            is_permanent = True
            category = "person_name"
            decay_rate = 1e-8
            name_match = re.search(r"(?:name is|i am)\s+([A-Z][a-zA-Z]+)", fact)
            if name_match:
                name = name_match.group(1)
                entities.append(Entity(label=name, type="person", role="subject"))
                facets["name"] = name
        elif "like" in fact_low or "love" in fact_low:
            category = "preference"
            decay_rate = 5e-7
            liked = re.findall(r"(?:like|love)\s+([a-zA-Z]+)", fact_low)
            for item in liked:
                facets.setdefault("likes", item)
                entities.append(Entity(label=item, type="concept", role="object"))
        else:
            category = "misc"
            decay_rate = 5e-7

        return category, facets, entities, decay_rate, is_permanent

    def _extract_topics(self, fact: str) -> List[str]:
        tokens = [tok.strip(",") for tok in fact.lower().split() if len(tok) > 3]
        return sorted(set(tokens))[:5]

    def _canonicalize_text(self, fact: str) -> str:
        fact = fact.strip()
        if not fact.endswith("."):
            fact += "."
        return fact


__all__ = ["NEPSummarizer"]
