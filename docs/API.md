# API Reference

All routes are served from the FastAPI app (`app.main:app`). JSON only.

## `GET /health`
- Returns `{status: "ok", config: {...}}`.

## `POST /ingest`
- Body:
```json
{
  "user_id": "user-123",
  "text": "I live in Paris. I am in London visiting.",
  "citations": [{"kind": "chat", "ref": "msg-1"}]
}
```
- Response (`IngestResponse`):
```json
{
  "created": [...],   // new NEPs
  "updated": [...],   // overwrote existing NEPs (same IDs)
  "archived": [...]   // deprecated copies with raised decay
}
```

## `POST /retrieve`
- Body:
```json
{"user_id": "user-123", "query": "Where do I live?", "top_m": 6}
```
- Response (`RetrieveResponse`):
```json
{
  "results": [
    {
      "nep": { "...": "NEP fields (vector omitted)" },
      "score": 0.83,
      "entropy": 0.42
    }
  ]
}
```
- Side effects: updates `last_accessed` on returned NEPs.

## `GET /neps`
- Optional query `?user_id=...` to filter.
- Returns array of NEP JSON objects.

## `POST /prune`
- Body/query: `threshold` (default `0.1`).
- Deletes NEPs whose decayed strength drops below threshold. Returns `{removed: <count>}`.

## `POST /reset`
- Deletes all NEPs. Response: `{"deleted": <count>}`.

## Notes
- Storage: SQLite file under `backend/data/neps.db` plus in-memory per-user FAISS HNSW indices.
- Embeddings: SentenceTransformers (`all-MiniLM-L6-v2`) by default; falls back to deterministic hash embedder for offline use.
