"""SQLite + FAISS backed NEP storage."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import faiss  # type: ignore
import numpy as np
import orjson

from .embeddings import NEPEmbedder, cosine
from .models import NEP


class NEPStore:
    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        embedder: Optional[NEPEmbedder] = None,
    ) -> None:
        base = Path(__file__).resolve().parent
        self.db_path = db_path or (base.parent / "data" / "neps.db")
        # Avoid unnecessary mkdir calls (LangGraph dev flags blocking ops)
        if not self.db_path.parent.exists():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or NEPEmbedder()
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
            CREATE TABLE IF NOT EXISTS neps (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                nep_hash TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                last_accessed TEXT NOT NULL,
                decay_rate REAL NOT NULL,
                sentiment TEXT NOT NULL,
                memory_category TEXT NOT NULL,
                topics BLOB NOT NULL,
                entities BLOB NOT NULL,
                facets BLOB NOT NULL,
                citations BLOB NOT NULL,
                canonical_text TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                meta BLOB NOT NULL,
                vector BLOB NOT NULL
            );
        """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_neps_user ON neps(user_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_neps_hash ON neps(nep_hash);")
        self._conn.commit()

    def _row_to_nep(self, row: sqlite3.Row) -> NEP:
        def load(blob: bytes) -> object:
            return orjson.loads(blob) if isinstance(blob, (bytes, bytearray)) else []

        return NEP(
            id=row["id"],
            user_id=row["user_id"],
            nep_hash=row["nep_hash"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            decay_rate=row["decay_rate"],
            sentiment=row["sentiment"],
            memory_category=row["memory_category"],
            topics=load(row["topics"]),
            entities=load(row["entities"]),
            facets=load(row["facets"]),
            citations=load(row["citations"]),
            canonical_text=row["canonical_text"],
            embedding_model=row["embedding_model"],
            meta=load(row["meta"]),
            vector=list(np.frombuffer(row["vector"], dtype=np.float32)) if row["vector"] else None,
        )

    def _warm_index(self) -> None:
        cur = self._conn.execute("SELECT * FROM neps;")
        for row in cur.fetchall():
            nep = self._row_to_nep(row)
            if nep.vector:
                self._index_vector(nep.user_id, nep.id, np.array(nep.vector, dtype=np.float32))

    def _index_vector(self, user_id: str, nep_id: str, vector: np.ndarray) -> None:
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
        bucket["ids"].append(nep_id)

    # ------------------------------------------------------------------ #
    def upsert(self, nep: NEP) -> NEP:
        if not nep.vector:
            nep.vector = self.embedder.embed(nep.canonical_text)
        payload = (
            nep.id,
            nep.user_id,
            nep.nep_hash,
            nep.timestamp.isoformat(),
            nep.last_accessed.isoformat(),
            nep.decay_rate,
            nep.sentiment,
            nep.memory_category,
            orjson.dumps(nep.topics),
            orjson.dumps([e.model_dump() for e in nep.entities]),
            orjson.dumps(nep.facets),
            orjson.dumps([c.model_dump() for c in nep.citations]),
            nep.canonical_text,
            nep.embedding_model,
            orjson.dumps(nep.meta),
            np.asarray(nep.vector, dtype=np.float32).tobytes(),
        )
        cur = self._conn.execute(
            """
            INSERT INTO neps (
                id, user_id, nep_hash, timestamp, last_accessed, decay_rate,
                sentiment, memory_category, topics, entities, facets, citations,
                canonical_text, embedding_model, meta, vector
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id=excluded.user_id,
                nep_hash=excluded.nep_hash,
                timestamp=excluded.timestamp,
                last_accessed=excluded.last_accessed,
                decay_rate=excluded.decay_rate,
                sentiment=excluded.sentiment,
                memory_category=excluded.memory_category,
                topics=excluded.topics,
                entities=excluded.entities,
                facets=excluded.facets,
                citations=excluded.citations,
                canonical_text=excluded.canonical_text,
                embedding_model=excluded.embedding_model,
                meta=excluded.meta,
                vector=excluded.vector;
            """,
            payload,
        )
        self._conn.commit()
        self._index_vector(nep.user_id, nep.id, np.array(nep.vector, dtype=np.float32))
        return nep

    def get(self, nep_id: str) -> Optional[NEP]:
        cur = self._conn.execute("SELECT * FROM neps WHERE id=?;", (nep_id,))
        row = cur.fetchone()
        return self._row_to_nep(row) if row else None

    def list_recent(self, *, limit: int = 64) -> List[NEP]:
        cur = self._conn.execute(
            "SELECT * FROM neps ORDER BY timestamp DESC LIMIT ?;",
            (limit,),
        )
        return [self._row_to_nep(row) for row in cur.fetchall()]

    def list_by_user(self, user_id: str) -> List[NEP]:
        cur = self._conn.execute("SELECT * FROM neps WHERE user_id=?;", (user_id,))
        return [self._row_to_nep(row) for row in cur.fetchall()]

    def search(
        self,
        *,
        user_id: str,
        query_vector: List[float],
        top_k: int = 8,
        category: Optional[str] = None,
    ) -> List[Tuple[NEP, float]]:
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
        results: List[Tuple[NEP, float]] = []
        for i, score in zip(idxs[0], scores[0]):
            if i < 0 or i >= len(ids):
                continue
            nep_id = ids[i]
            nep = self.get(nep_id)
            if not nep:
                continue
            if category and nep.memory_category != category:
                continue
            results.append((nep, float(score)))
        return results

    def update_last_accessed(self, nep_ids: Iterable[str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.executemany(
            "UPDATE neps SET last_accessed=? WHERE id=?;",
            [(now, nep_id) for nep_id in nep_ids],
        )
        self._conn.commit()

    def reset(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM neps;")
        count = cur.fetchone()[0]
        self._conn.execute("DELETE FROM neps;")
        self._conn.commit()
        self._indices.clear()
        if self.db_path.exists():
            os.remove(self.db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_tables()
        return count

    def prune_by_decay(self, threshold: float = 0.1) -> int:
        """Remove NEPs whose strength has decayed below a threshold."""
        rows = self.list_recent(limit=100000)
        now = datetime.now(timezone.utc)
        to_delete: List[str] = []
        for nep in rows:
            age = min(nep.age_seconds, nep.last_accessed_age_seconds)
            weight = np.exp(-nep.decay_rate * age)
            if weight < threshold:
                to_delete.append(nep.id)
        if not to_delete:
            return 0
        self._conn.executemany("DELETE FROM neps WHERE id=?;", [(nid,) for nid in to_delete])
        self._conn.commit()
        self._indices.clear()
        self._warm_index()
        return len(to_delete)


__all__ = ["NEPStore", "cosine"]
