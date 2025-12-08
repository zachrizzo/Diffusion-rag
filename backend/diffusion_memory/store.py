"""SQLite + FAISS backed Memory storage."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import faiss  # type: ignore
import numpy as np
import orjson

from .embeddings import Embedder, cosine
from .models import MemoryItem


class MemoryStore:
    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        base = Path(__file__).resolve().parent
        self.db_path = db_path or (base.parent / "data" / "memories.db")
        # Avoid unnecessary mkdir calls
        if not self.db_path.parent.exists():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder()
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_tables()
        self._indices: Dict[str, Dict[str, object]] = {}
        self._warm_index()

    # ------------------------------------------------------------------ #
    def _init_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                last_accessed TEXT NOT NULL,
                decay_rate REAL NOT NULL,
                content TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                meta BLOB NOT NULL,
                vector BLOB NOT NULL
            );
        """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);")
        self._conn.commit()

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryItem:
        def load(blob: bytes) -> object:
            return orjson.loads(blob) if isinstance(blob, (bytes, bytearray)) else []

        return MemoryItem(
            id=row["id"],
            user_id=row["user_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            decay_rate=row["decay_rate"],
            content=row["content"],
            embedding_model=row["embedding_model"],
            meta=load(row["meta"]),
            vector=list(np.frombuffer(row["vector"], dtype=np.float32)) if row["vector"] else None,
        )

    def _warm_index(self) -> None:
        cur = self._conn.execute("SELECT * FROM memories;")
        for row in cur.fetchall():
            mem = self._row_to_memory(row)
            if mem.vector:
                self._index_vector(mem.user_id, mem.id, np.array(mem.vector, dtype=np.float32))

    def _index_vector(self, user_id: str, mem_id: str, vector: np.ndarray) -> None:
        if user_id not in self._indices:
            index = faiss.IndexHNSWFlat(self.embedder.dimension, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = 64
            index.hnsw.efConstruction = 200
            self._indices[user_id] = {"index": index, "ids": []}
        vector = vector.astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return
        vector = vector / norm
        bucket = self._indices[user_id]
        bucket["index"].add(vector.reshape(1, -1))
        bucket["ids"].append(mem_id)

    # ------------------------------------------------------------------ #
    def upsert(self, mem: MemoryItem) -> MemoryItem:
        if not mem.vector:
            mem.vector = self.embedder.embed(mem.content)
        payload = (
            mem.id,
            mem.user_id,
            mem.timestamp.isoformat(),
            mem.last_accessed.isoformat(),
            mem.decay_rate,
            mem.content,
            mem.embedding_model,
            orjson.dumps(mem.meta),
            np.asarray(mem.vector, dtype=np.float32).tobytes(),
        )
        cur = self._conn.execute(
            """
            INSERT INTO memories (
                id, user_id, timestamp, last_accessed, decay_rate,
                content, embedding_model, meta, vector
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id=excluded.user_id,
                timestamp=excluded.timestamp,
                last_accessed=excluded.last_accessed,
                decay_rate=excluded.decay_rate,
                content=excluded.content,
                embedding_model=excluded.embedding_model,
                meta=excluded.meta,
                vector=excluded.vector;
            """,
            payload,
        )
        self._conn.commit()
        self._index_vector(mem.user_id, mem.id, np.array(mem.vector, dtype=np.float32))
        return mem

    def upsert_batch(
        self,
        memories: List[MemoryItem],
        batch_size: int = 128,
        show_progress: bool = True,
    ) -> List[MemoryItem]:
        """
        Batch upsert multiple memories efficiently.
        
        This is MUCH faster than calling upsert() in a loop because it:
        1. Batch-computes embeddings (biggest win)
        2. Uses executemany for SQLite
        3. Batch-adds vectors to FAISS
        4. Single commit at the end
        """
        if not memories:
            return []

        # Separate memories that need embeddings from those that already have them
        needs_embedding = []
        needs_embedding_indices = []
        
        for i, mem in enumerate(memories):
            if not mem.vector:
                needs_embedding.append(mem.content)
                needs_embedding_indices.append(i)
        
        # Batch compute embeddings for all memories that need them
        if needs_embedding:
            embeddings = self.embedder.embed_many(
                needs_embedding,
                batch_size=batch_size,
                show_progress=show_progress,
            )
            for idx, embedding in zip(needs_embedding_indices, embeddings):
                memories[idx].vector = embedding

        # Prepare payloads for batch insert
        payloads = []
        for mem in memories:
            payloads.append((
                mem.id,
                mem.user_id,
                mem.timestamp.isoformat(),
                mem.last_accessed.isoformat(),
                mem.decay_rate,
                mem.content,
                mem.embedding_model,
                orjson.dumps(mem.meta),
                np.asarray(mem.vector, dtype=np.float32).tobytes(),
            ))

        # Batch insert with executemany (much faster than individual executes)
        self._conn.executemany(
            """
            INSERT INTO memories (
                id, user_id, timestamp, last_accessed, decay_rate,
                content, embedding_model, meta, vector
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id=excluded.user_id,
                timestamp=excluded.timestamp,
                last_accessed=excluded.last_accessed,
                decay_rate=excluded.decay_rate,
                content=excluded.content,
                embedding_model=excluded.embedding_model,
                meta=excluded.meta,
                vector=excluded.vector;
            """,
            payloads,
        )
        self._conn.commit()

        # Batch add to FAISS index
        self._index_vectors_batch(memories)

        return memories

    def _index_vectors_batch(self, memories: List[MemoryItem]) -> None:
        """Batch add vectors to FAISS index, grouped by user_id."""
        # Group by user_id for efficient indexing
        by_user: Dict[str, List[Tuple[str, np.ndarray]]] = {}
        for mem in memories:
            if mem.vector:
                vec = np.array(mem.vector, dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                    if mem.user_id not in by_user:
                        by_user[mem.user_id] = []
                    by_user[mem.user_id].append((mem.id, vec))

        for user_id, items in by_user.items():
            if user_id not in self._indices:
                index = faiss.IndexHNSWFlat(self.embedder.dimension, 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efSearch = 64
                index.hnsw.efConstruction = 200
                self._indices[user_id] = {"index": index, "ids": []}
            
            bucket = self._indices[user_id]
            
            # Batch add vectors to FAISS
            vectors = np.array([item[1] for item in items], dtype=np.float32)
            bucket["index"].add(vectors)
            bucket["ids"].extend([item[0] for item in items])

    def get(self, mem_id: str) -> Optional[MemoryItem]:
        cur = self._conn.execute("SELECT * FROM memories WHERE id=?;", (mem_id,))
        row = cur.fetchone()
        return self._row_to_memory(row) if row else None

    def list_recent(self, *, limit: int = 64) -> List[MemoryItem]:
        cur = self._conn.execute(
            "SELECT * FROM memories ORDER BY timestamp DESC LIMIT ?;",
            (limit,),
        )
        return [self._row_to_memory(row) for row in cur.fetchall()]

    def list_by_user(self, user_id: str) -> List[MemoryItem]:
        cur = self._conn.execute("SELECT * FROM memories WHERE user_id=?;", (user_id,))
        return [self._row_to_memory(row) for row in cur.fetchall()]

    def search(
        self,
        *,
        user_id: str,
        query_vector: List[float],
        top_k: int = 8,
    ) -> List[Tuple[MemoryItem, float]]:
        if user_id not in self._indices or not query_vector:
            return []
        bucket = self._indices[user_id]
        index: faiss.Index = bucket["index"]  # type: ignore[assignment]
        ids: List[str] = bucket["ids"]  # type: ignore[assignment]
        vector = np.array(query_vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return []
        vector = vector / norm
        k = min(top_k, len(ids))
        scores, idxs = index.search(vector.reshape(1, -1), k)
        results: List[Tuple[MemoryItem, float]] = []
        for i, score in zip(idxs[0], scores[0]):
            if i < 0 or i >= len(ids):
                continue
            mem_id = ids[i]
            mem = self.get(mem_id)
            if not mem:
                continue
            results.append((mem, float(score)))
        return results

    def update_last_accessed(self, mem_ids: Iterable[str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.executemany(
            "UPDATE memories SET last_accessed=? WHERE id=?;",
            [(now, mem_id) for mem_id in mem_ids],
        )
        self._conn.commit()

    def reset(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM memories;")
        count = cur.fetchone()[0]
        self._conn.execute("DELETE FROM memories;")
        self._conn.commit()
        self._indices.clear()
        if self.db_path.exists():
            os.remove(self.db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_tables()
        return count

    def prune_by_decay(self, threshold: float = 0.1) -> int:
        """Remove items whose strength has decayed below a threshold."""
        rows = self.list_recent(limit=100000)
        to_delete: List[str] = []
        for mem in rows:
            age = min(mem.age_seconds, mem.last_accessed_age_seconds)
            weight = np.exp(-mem.decay_rate * age)
            if weight < threshold:
                to_delete.append(mem.id)
        if not to_delete:
            return 0
        self._conn.executemany("DELETE FROM memories WHERE id=?;", [(nid,) for nid in to_delete])
        self._conn.commit()
        self._indices.clear()
        self._warm_index()
        return len(to_delete)


__all__ = ["MemoryStore", "cosine"]
