"""Data models for Diffusion Memory system."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, List, Optional
import uuid

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    """A single memory item stored in the system."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decay_rate: float = 1e-7
    content: str
    embedding_model: str = "all-MiniLM-L6-v2"
    meta: Any = Field(default_factory=dict)
    vector: Optional[List[float]] = None

    class Config:
        arbitrary_types_allowed = True

    @property
    def age_seconds(self) -> float:
        """Seconds since creation."""
        now = datetime.now(timezone.utc)
        ts = self.timestamp if self.timestamp.tzinfo else self.timestamp.replace(tzinfo=timezone.utc)
        return (now - ts).total_seconds()

    @property
    def last_accessed_age_seconds(self) -> float:
        """Seconds since last access."""
        now = datetime.now(timezone.utc)
        la = self.last_accessed if self.last_accessed.tzinfo else self.last_accessed.replace(tzinfo=timezone.utc)
        return (now - la).total_seconds()


class MemoryRetrieval(BaseModel):
    """Result of a memory retrieval operation."""

    item: MemoryItem
    score: float
    entropy: float

    class Config:
        arbitrary_types_allowed = True


__all__ = ["MemoryItem", "MemoryRetrieval"]
