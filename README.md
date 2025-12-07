# EGD-RAG with Neural Evidence Packs (NEPs)

Production-grade prototype of the Entropy-Guided Diffusion RAG system. NEPs are atomic memories (one primary fact/entity) carrying decay, sentiment, and update metadata. Retrieval diffuses a probability field over vector space anchored to the user + query embeddings—no explicit graph edges needed.

- **Edge-less retrieval:** Entropy-guided diffusion with annealing, decay weighting, sentiment nudge, and per-user sharded FAISS search.
- **Smart ingestion:** Prefer LLM-generated NEPs end-to-end; still has regex + sim-search fallback for update vs. create (`I live in` → update, `I am in` → create temp), conflict deprecation via decay bump.
- **Storage:** SQLite for NEP blobs; FAISS HNSW for vectors; isolation by `user_id`.
- **APIs:** FastAPI `/ingest`, `/retrieve`, `/neps`, `/prune`, `/reset`, `/health`.
- **Docs:** `docs/Method.md` (design/pseudocode), `docs/API.md` (REST).

## Quickstart

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e .
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# optional: export SENTENCE_TRANSFORMERS_HOME to cache models
```

Hit the API:

```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" \
  -d '{"user_id":"user-123","text":"I live in Paris. I am in London visiting."}'
curl -X POST http://localhost:8000/retrieve -H "Content-Type: application/json" \
  -d '{"user_id":"user-123","query":"Where do I live?","top_m":4}'
```

## Tests & Benchmarks

```bash
cd backend
pytest
```

The tests cover hashing, ingestion rules (update vs. create), decay pruning, and diffusion retrieval logic. Add benchmarks under `backend/bench/` to compare against vanilla RAG/GraphRAG/Mem0 as needed.

## Repo Layout

- `backend/nep_memory/`: NEP schema, hashing, embeddings (SentenceTransformers with hashed fallback), SQLite+FAISS store, summarizer, diffusion retrieval.
- `backend/app/`: FastAPI wiring.
- `backend/tests/`: Pytest coverage of ingestion + retrieval behaviors.
- `docs/`: Methodology + API reference.
- `frontend/`: Existing UI scaffold (untouched for this prototype).

See `docs/Method.md` for a walk-through of the EGD-RAG algorithm and NEP lifecycle.
