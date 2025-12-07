from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nep_memory import NEPStore, NEPSummarizer, compute_nep_hash, entropy_guided_retrieval, get_default_config
from nep_memory.models import NEP
from nep_memory.llm_generator import LLMNEPGenerator


class FakeEmbedder:
    """Deterministic tiny embedder for tests."""

    def __init__(self) -> None:
        self.dimension = 4
        self.model_name = "fake-embed"

    def embed(self, text: str):
        text_low = text.lower()
        if "paris" in text_low:
            return [1.0, 0.0, 0.0, 0.0]
        if "london" in text_low:
            return [0.0, 1.0, 0.0, 0.0]
        if "berlin" in text_low:
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]


def test_compute_nep_hash_stable():
    h1 = compute_nep_hash(
        canonical_text="Alice lives in Paris.",
        memory_category="location_profile",
        topics=["paris", "lives"],
        entities=[],
    )
    h2 = compute_nep_hash(
        canonical_text="Alice lives in Paris.",
        memory_category="location_profile",
        topics=["lives", "paris"],
        entities=[],
    )
    h3 = compute_nep_hash(
        canonical_text="Alice lives in Berlin.",
        memory_category="location_profile",
        topics=["lives", "berlin"],
        entities=[],
    )
    assert h1 == h2
    assert h1 != h3


def test_summarizer_update_and_temp(tmp_path: Path):
    embedder = FakeEmbedder()
    store = NEPStore(db_path=tmp_path / "neps.db", embedder=embedder)
    summarizer = NEPSummarizer(store, embedder=embedder)

    result1 = summarizer.ingest(user_id="user-1", text="I live in Paris.")
    assert len(result1.created) == 1
    assert result1.created[0].memory_category == "location_profile"
    created_id = result1.created[0].id

    # Permanent pattern should update the existing NEP and archive the old one
    result2 = summarizer.ingest(user_id="user-1", text="I live in Paris now.")
    assert len(result2.updated) == 1
    assert result2.updated[0].id == created_id
    assert len(result2.archived) == 1
    assert result2.archived[0].decay_rate >= 1e-6

    # Temporary pattern should create a new travel_event NEP
    result3 = summarizer.ingest(user_id="user-1", text="I am in Berlin for a trip.")
    assert len(result3.created) == 1
    assert result3.created[0].memory_category == "travel_event"
    assert result3.created[0].decay_rate == pytest.approx(1e-6)


def test_entropy_guided_retrieval_respects_recency(tmp_path: Path):
    embedder = FakeEmbedder()
    store = NEPStore(db_path=tmp_path / "neps.db", embedder=embedder)

    now = datetime.now(timezone.utc)
    old_time = now - timedelta(days=30)

    # Older NEP with slower decay
    slow_nep = NEP(
        id="nep-old",
        user_id="user-2",
        nep_hash="hash-old",
        timestamp=old_time,
        last_accessed=old_time,
        decay_rate=1e-8,
        sentiment="neu",
        memory_category="misc",
        topics=["paris"],
        entities=[],
        facets={},
        citations=[],
        canonical_text="Trip to Paris.",
        embedding_model=embedder.model_name,
        vector=embedder.embed("Paris"),
    )
    store.upsert(slow_nep)

    # Fresh NEP with higher decay but recent access
    fresh_nep = NEP(
        id="nep-new",
        user_id="user-2",
        nep_hash="hash-new",
        timestamp=now,
        last_accessed=now,
        decay_rate=1e-6,
        sentiment="neu",
        memory_category="misc",
        topics=["berlin"],
        entities=[],
        facets={},
        citations=[],
        canonical_text="Currently in Berlin.",
        embedding_model=embedder.model_name,
        vector=embedder.embed("Berlin"),
    )
    store.upsert(fresh_nep)

    results = entropy_guided_retrieval(store=store, user_id="user-2", query="paris", top_m=2, config=get_default_config())
    assert results, "retrieval returns results"
    # Top result should reference Paris due to similarity even if old
    assert results[0].nep.id == "nep-old"

    # last_accessed should be bumped for the returned NEPs
    updated = store.get("nep-old")
    assert updated
    assert updated.last_accessed > old_time


def test_prune_by_decay(tmp_path: Path):
    embedder = FakeEmbedder()
    store = NEPStore(db_path=tmp_path / "neps.db", embedder=embedder)
    ancient_time = datetime.now(timezone.utc) - timedelta(days=365)

    stale_nep = NEP(
        id="nep-stale",
        user_id="user-3",
        nep_hash="hash-stale",
        timestamp=ancient_time,
        last_accessed=ancient_time,
        decay_rate=1e-4,
        sentiment="neu",
        memory_category="misc",
        topics=["old"],
        entities=[],
        facets={},
        citations=[],
        canonical_text="Very old fact.",
        embedding_model=embedder.model_name,
        vector=embedder.embed("old"),
    )
    store.upsert(stale_nep)

    removed = store.prune_by_decay(threshold=0.05)
    assert removed == 1
    assert store.list_recent() == []


def test_summarizer_uses_llm_generator(tmp_path: Path):
    class FakeLLM:
        def invoke(self, messages):
            # Return a JSON array inside a markdown block to mirror common LLM output.
            return type("Resp", (), {"content": """```json
            [{
              "canonical_text": "Alex lives in Paris",
              "sentiment": "pos",
              "memory_category": "location_profile",
              "topics": ["paris", "lives"],
              "entities": [{"label":"Alex","type":"person","role":"subject"}],
              "facets": {"residence":"Paris"},
              "decay_rate": 1e-8
            }]
            ```"""})

    embedder = FakeEmbedder()
    generator = LLMNEPGenerator(FakeLLM(), embedder=embedder)
    store = NEPStore(db_path=tmp_path / "neps.db", embedder=embedder)
    summarizer = NEPSummarizer(store, embedder=embedder, nep_generator=generator)

    result = summarizer.ingest(user_id="user-llm", text="ignored due to llm path")
    assert len(result.created) == 1
    assert result.created[0].memory_category == "location_profile"
