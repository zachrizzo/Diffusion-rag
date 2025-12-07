"""Pydantic models for Neural Evidence Packs and API shapes."""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Sentiment = Literal["pos", "neu", "neg"]
MemoryCategory = Literal[
    "person_name",
    "person_profile",
    "preference",
    "pet_profile",
    "task",
    "event",
    "project_fact",
    "definition",
    "bug",
    "location_profile",
    "travel_event",
    "misc",
]
EntityRole = Literal["subject", "object", "owner", "location", "time", "other"]
EntityType = Literal["person", "pet", "project", "location", "org", "concept", "date", "other"]


class LocationRef(BaseModel):
    page: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    path: Optional[str] = None
    row_id: Optional[str] = None


class Citation(BaseModel):
    kind: Literal["chat", "doc", "code", "web", "db", "synthetic"]
    ref: Optional[str] = None
    location: Optional[LocationRef] = None


class Entity(BaseModel):
    label: str
    type: EntityType = "other"
    subtype: Optional[str] = None
    role: EntityRole = "other"


class NEP(BaseModel):
    """Canonical NEP representation."""

    id: str = Field(default_factory=lambda: f"nep-{uuid.uuid4().hex}")
    user_id: str
    nep_hash: str
    timestamp: datetime
    last_accessed: datetime
    decay_rate: float = 1e-8
    sentiment: Sentiment = "neu"
    memory_category: MemoryCategory = "misc"
    topics: List[str] = Field(default_factory=list)
    entities: List[Entity] = Field(default_factory=list)
    facets: Dict[str, str] = Field(default_factory=dict)
    citations: List[Citation] = Field(default_factory=list)
    canonical_text: str
    embedding_model: str = "hash-embed"
    meta: Dict[str, Any] = Field(default_factory=dict)
    vector: Optional[List[float]] = Field(default=None, description="Dense embedding", exclude=True)

    @property
    def age_seconds(self) -> float:
        return (datetime.now(timezone.utc) - self.timestamp).total_seconds()

    @property
    def last_accessed_age_seconds(self) -> float:
        return (datetime.now(timezone.utc) - self.last_accessed).total_seconds()


class NEPRetrieval(BaseModel):
    nep: NEP
    score: float
    entropy: float


class NEPIngestResult(BaseModel):
    created: List[NEP] = Field(default_factory=list)
    updated: List[NEP] = Field(default_factory=list)
    archived: List[NEP] = Field(default_factory=list)


def compute_nep_hash(
    *,
    canonical_text: str,
    memory_category: str,
    topics: List[str],
    entities: List[Entity],
) -> str:
    """Stable hash for conflict detection and dedupe."""
    normalized_text = canonical_text.strip().lower()
    sorted_topics = ",".join(sorted(topics or []))
    entity_bits = []
    for ent in sorted(entities, key=lambda e: (e.label.lower(), e.type, e.role)):
        entity_bits.append(f"{ent.label.lower()}:{ent.type}:{ent.role}")
    payload = "|".join([normalized_text, memory_category, sorted_topics, ";".join(entity_bits)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "Citation",
    "Entity",
    "LocationRef",
    "NEP",
    "NEPIngestResult",
    "NEPRetrieval",
    "Sentiment",
    "MemoryCategory",
    "compute_nep_hash",
]
