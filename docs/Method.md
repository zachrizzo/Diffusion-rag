# Method: Entropy-Guided Diffusion RAG with NEPs

## NEP Schema

```json
{
  "id": "string-uuid",
  "user_id": "string-uuid",
  "nep_hash": "sha256 over canonical core",
  "timestamp": "ISO-8601",
  "last_accessed": "ISO-8601",
  "decay_rate": 0.00000012,
  "sentiment": "pos|neu|neg",
  "memory_category": "person_name|person_profile|preference|pet_profile|task|event|project_fact|definition|bug|location_profile|travel_event|misc",
  "topics": ["keywords"],
  "entities": [{"label": "Paris", "type": "location", "subtype": "", "role": "subject"}],
  "facets": {"residence": "Paris"},
  "citations": [{"kind": "chat|doc|code|web|db", "ref": "msg-1"}],
  "canonical_text": "short factual summary",
  "embedding_model": "all-MiniLM-L6-v2",
  "meta": {"history": "Prev: AZ (updated 2025-11-16)"}
}
```

- One primary fact/entity per NEP; split independent ideas.
- `sentiment` lightly influences retrieval.
- `decay_rate` controls fade speed; `last_accessed` is refreshed on retrieval.
- `nep_hash` dedupes conflicts across topic/entity sets.

## Storage

- SQLite (`backend/data/neps.db`) for raw NEP blobs.
- FAISS HNSW (per-`user_id` shards) for vector search.
- Persistence code lives in `nep_memory.store.NEPStore`.

## Ingestion (NEPSummarizer)

Preferred path: the LLM returns full NEPs (canonical_text, sentiment, decay_rate, category, topics, entities, facets). The summarizer upserts them and still applies conflict/update handling (archive + history + decay bump). If no generator is passed, it falls back to heuristics:
1. Split input into facts via sentence boundaries.
2. Detect sentiment (`pos|neu|neg`) from tone keywords.
3. Classify update vs. create:
   - `I live in|moved to|my home is` → permanent `location_profile`, slow decay (`1e-8`), updates matching NEP when similarity ≥ 0.7.
   - `I am in|visiting|currently in` → temporary `travel_event`, fast decay (`1e-6`), always create.
   - `name is|I am <Name>` → `person_name`, slow decay.
   - Otherwise → `misc`/`preference` with moderate decay.
4. Conflict handling: on permanent update with a close match, archive the old NEP (raise decay) and overwrite the original ID with new text/hash while recording `meta.history`.
5. Hash: `sha256(normalized_text|category|sorted_topics|sorted_entities)`.

LangGraph flow (suggested): input → memory lookup → in parallel {LLM response node, NEP-generation node}; the NEP node can run async and does not block the response path.

## Retrieval (entropy_guided_retrieval)

- Anchors: user embedding + query embedding (SentenceTransformers, hashed fallback available).
- Candidate pool: FAISS search (`init_K=48`, `K_max=256`), per-user shard.
- Diffusion loop (default config in `nep_memory.config.get_default_config`):
  - Blend similarities: `alpha*q_sim + beta*neighbor_sim + gamma*u_sim`.
  - Softmax with temperature `T` (starts at `T0=0.07`, anneals by `eps=0.01`).
  - Entropy check: stop when `H < tau_H` or `p_max > 1 - eps`, up to `T_max=3`.
- Scoring: `lambda_p * p + lambda_r * recency(decay) + lambda_e * entity_hit`.
- Recency: `exp(-(decay_rate + decay_global_lambda + lambda_r) * age_seconds)` using min of `timestamp`/`last_accessed`.
- Updates `last_accessed` for returned NEPs.

## Config (defaults)

```
init_K=48, T0=0.07, k_nn=16, K_max=256, T_max=3, tau_H=1.0, eps=0.01
alpha=0.5, beta=0.35, gamma=0.15
lambda_p=0.4, lambda_r=0.1, lambda_e=0.05
decay_global_lambda=1.2e-7
```

## Benchmarks & Validation

- Target: 2–4x GraphRAG retrieval speed with near recall on synthetic multi-hop/personal data.
- Ablations: vanilla RAG vs. EGD-RAG; with/without decay resets; update sequences (`live in` vs `am in`).
- Tests (in `backend/tests`) cover hashing, update/create logic, pruning, and retrieval entropy behavior.
