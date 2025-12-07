"""Local mem0-style memory store for offline benchmarking."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import orjson

from nep_memory.embeddings import NEPEmbedder
from nep_memory.store import cosine


@dataclass
class LocalMemory:
    memory_id: str
    session_id: str
    text: str
    response: str
    vector: List[float]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_json(self) -> Dict:
        return {
            "memory_id": self.memory_id,
            "session_id": self.session_id,
            "text": self.text,
            "response": self.response,
            "vector": self.vector,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_json(cls, data: Dict) -> "LocalMemory":
        created = data.get("created_at")
        created_dt = datetime.fromisoformat(created) if created else datetime.now(timezone.utc)
        return cls(
            memory_id=data["memory_id"],
            session_id=data["session_id"],
            text=data["text"],
            response=data.get("response", ""),
            vector=data.get("vector", []),
            created_at=created_dt,
        )


class LocalMem0Store:
    def __init__(
        self,
        *,
        path: Optional[Path] = None,
        embedder: Optional[NEPEmbedder] = None,
    ) -> None:
        self.path = path or Path(__file__).resolve().parent.parent / "data" / "mem0_memories.jsonl"
        self.embedder = embedder or NEPEmbedder()
        self._memories: List[LocalMemory] = []
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                payload = orjson.loads(line)
                self._memories.append(LocalMemory.from_json(payload))

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as fh:
            for memory in self._memories:
                fh.write(orjson.dumps(memory.to_json(), option=orjson.OPT_APPEND_NEWLINE | orjson.OPT_SORT_KEYS))

    # ------------------------------------------------------------------
    def add(self, *, session_id: str, text: str, response: str) -> LocalMemory:
        vector = self.embedder.embed(text)
        memory = LocalMemory(
            memory_id=f"mem:{len(self._memories)+1}",
            session_id=session_id,
            text=text,
            response=response,
            vector=vector,
        )
        self._memories.append(memory)
        self._persist()
        return memory

    def search(self, *, session_id: str, query: str, top_k: int = 5) -> List[Dict]:
        if not self._memories:
            return []
        query_vector = self.embedder.embed(query)
        rows: List[Tuple[LocalMemory, float]] = []
        for memory in self._memories:
            # Global memory: search across all sessions
            score = cosine(query_vector, memory.vector)
            if score <= 0:
                continue
            rows.append((memory, score))
        rows.sort(key=lambda item: item[1], reverse=True)
        results = []
        for memory, score in rows[:top_k]:
            results.append(
                {
                    "memory": memory.text,
                    "response": memory.response,
                    "score": score,
                    "memory_id": memory.memory_id,
                    "created_at": memory.created_at.isoformat(),
                }
            )
        return results

    def reset(self) -> int:
        count = len(self._memories)
        self._memories.clear()
        if self.path.exists():
            self.path.unlink()
        return count
