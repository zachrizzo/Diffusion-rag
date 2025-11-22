# Defusion RAG - Entropy-Guided Diffusion Retrieval System

A sophisticated Retrieval-Augmented Generation (RAG) system that uses **entropy-guided diffusion** to retrieve contextually relevant memories across conversation sessions. Built with LangGraph, FAISS, and OpenAI/Ollama.

---

## 🌟 Key Features

- **Entropy-Guided Diffusion Retrieval**: Iteratively refines search vectors based on Shannon entropy until optimal context is found
- **Cross-Session Memory Persistence**: Memories persist globally across all chat sessions via vector similarity
- **Dual LLM Support**: OpenAI (GPT-4o-mini) for production, Ollama (qwen3:32b) for local/bulk processing
- **Structured Knowledge Extraction**: Extracts entities, facts, relationships, intent, and importance scores
- **Memory Conflict Resolution**: Automatically deprecates outdated information when corrections are made
- **Bulk Ingestion Pipeline**: Process thousands of conversations efficiently with progress tracking
- **Modern Web UI**: Real-time chat interface with neural memory inspector and session management
- **RESTful API**: FastAPI backend with comprehensive endpoints for chat, query, and ingestion

---

## 🏗️ Architecture Overview

### Core Components

```
┌─────────────────────────────────────────────────────────────┐
│                        User Input                            │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    Chat Graph (LangGraph)                    │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐ │
│  │  Router  │──▶│ Retrieval│──▶│  Ingest  │──▶│ Generate │ │
│  │   Node   │   │   Node   │   │   Node   │   │   Node   │ │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘ │
└─────────────────────────────────────────────────────────────┘
                       │                    │
                       ▼                    ▼
        ┌──────────────────────┐  ┌──────────────────────┐
        │  Diffusion Retrieval │  │  Memory Extraction   │
        │       (graph.py)     │  │     (ingest.py)      │
        └──────────────────────┘  └──────────────────────┘
                       │                    │
                       ▼                    ▼
        ┌──────────────────────────────────────────────┐
        │         FAISS Vector Store                    │
        │  (1536-dim OpenAI or 768-dim Ollama)         │
        └──────────────────────────────────────────────┘
```

### Diffusion Retrieval Algorithm

The core innovation is **entropy-guided diffusion**:

1. **Seed**: Combine query vector (60%) + user anchor (40%)
2. **Retrieval**: kNN search in FAISS (k=10)
3. **Entropy Calculation**: Compute Shannon entropy of similarity distribution
4. **Diffusion**: If entropy > threshold, average neighbor embeddings → new search vector
5. **Iterate**: Repeat steps 2-4 for up to 3 hops until entropy stabilizes

```python
# Entropy Formula
H = -Σ(p_i * log(p_i))  where p_i = softmax(similarities)

# Diffusion Formula
new_vector = mean(embeddings of retrieved neighbors)
```

**Why it works**: High entropy = diverse/uncertain results → diffuse to neighbors for better context

---

## 📁 Project Structure

```
defusion_rag_2/
├── api.py                    # FastAPI server (main entry point)
├── chat_graph.py             # LangGraph chat orchestration
├── graph.py                  # Entropy-guided diffusion retrieval
├── ingest.py                 # Memory extraction & storage (OpenAI)
├── vector_store.py           # FAISS vector store wrapper
├── schema.py                 # Pydantic models (ChatNEP, Entity, Fact, etc.)
├── embeddings.py             # OpenAI embeddings (1536-dim)
│
├── ollama_embeddings.py      # Ollama embeddings (768-dim, local)
├── ollama_extractor.py       # Ollama extraction (qwen3:32b, local)
├── bulk_ingest_msc.py        # Bulk conversation ingestion
├── benchmark_retrieval.py    # Performance benchmarking suite
│
├── ui/
│   ├── index.html            # Chat interface
│   ├── app.js                # Frontend logic
│   └── style.css             # Styling
│
├── data/
│   ├── index.faiss           # FAISS index (auto-generated)
│   └── metadata.pkl          # NEP metadata (auto-generated)
│
├── requirements.txt          # Python dependencies
├── .env                      # API keys (create this)
└── start.sh                  # Quick start script
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **OpenAI API Key** (for production) OR **Ollama** (for local/free)
- **Git**

### Installation

```bash
# Clone repository
cd /path/to/defusion_rag_2

# Install dependencies
pip install -r requirements.txt

# Create .env file
cat > .env << EOF
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
EOF
```

### Option 1: OpenAI (Recommended for Production)

```bash
# Start server
python3 api.py

# Or use convenience script
./start.sh
```

### Option 2: Ollama (Free, Local)

```bash
# Install Ollama
brew install ollama  # macOS
# or visit https://ollama.ai

# Pull models
ollama pull qwen3:32b          # Extraction model (~20GB)
ollama pull nomic-embed-text   # Embedding model (~274MB)

# Start Ollama server
ollama serve

# Run bulk ingestion with Ollama
python3 bulk_ingest_msc.py --engine ollama --max-samples 1000
```

### Access the UI

Open browser: **http://localhost:8000/ui/index.html**

---

## 🎯 Usage Examples

### 1. Chat with Memory

```bash
# Start server
python3 api.py

# Open UI and try:
User: "My name is Alex and I live in Seattle."
AI: "Nice to meet you, Alex! I'll remember that you live in Seattle."

# Start new session (click "New Chat")
User: "Where do I live?"
AI: "You live in Seattle." ✅ (Retrieved from diffusion!)
```

### 2. Bulk Ingestion

```bash
# Ingest 1000 conversations from Anthropic HH-RLHF dataset
python3 bulk_ingest_msc.py \
  --dataset Anthropic/hh-rlhf \
  --max-samples 1000 \
  --batch-size 100 \
  --engine openai

# Or use Ollama (free)
python3 bulk_ingest_msc.py \
  --engine ollama \
  --max-samples 5000
```

### 3. API Endpoints

```bash
# Chat (with memory)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is my name?", "session_id": "abc123"}'

# Query (retrieval only)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "information about Seattle"}'

# Ingest (store memory)
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "I prefer dark roast coffee from Blue Bottle."}'

# Health check
curl http://localhost:8000/health

# List all memories
curl http://localhost:8000/memories

# Clear all memories
curl -X DELETE http://localhost:8000/memories
```

### 4. Benchmarking

```bash
# Run comprehensive retrieval benchmark
python3 benchmark_retrieval.py

# Outputs:
# - Indexing time
# - Retrieval latency (avg over 1000 queries)
# - Entropy statistics
# - Memory efficiency
```

---

## 🧠 Data Models

### ChatNEP (Neural Episodic Payload)

```python
{
  "segment_id": "uuid",
  "timestamp": "2025-11-22T12:00:00",
  "decay_rate": 0.1,  # Lower = more persistent
  "deprecated": false,
  "payload": {
    "summary": "User's name is Alex, lives in Seattle, works as software engineer",
    "entities": [
      {"name": "Alex", "type": "person"},
      {"name": "Seattle", "type": "place"}
    ],
    "facts": [
      {"content": "User lives in Seattle", "confidence": 0.95}
    ],
    "relationships": [
      {"source": "Alex", "relation": "lives_in", "target": "Seattle"}
    ],
    "intent": "sharing_info",  # or "query", "correction", "preference"
    "importance": 8,  # 1-10 scale
    "sentiment": 0.7  # 0.0-1.0
  }
}
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | OpenAI API key (required for OpenAI mode) |
| `OPENAI_MODEL` | `gpt-4o-mini` | LLM model for extraction/chat |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model (1536-dim) |

### Diffusion Parameters

Edit `graph.py`:

```python
ENTROPY_THRESHOLD = 0.8  # Higher = more diffusion iterations
MAX_HOPS = 3             # Maximum diffusion steps
```

### Vector Store

- **OpenAI**: 1536 dimensions (text-embedding-3-small)
- **Ollama**: 768 dimensions (nomic-embed-text)

⚠️ **IMPORTANT**: Switching between OpenAI/Ollama requires clearing the FAISS index:

```bash
rm data/index.faiss data/metadata.pkl
```

---

## 🔬 How It Works

### 1. Memory Ingestion Flow

```
User Input → LLM Extraction → Structured Payload → Embed Summary → Store in FAISS
```

**Example**:
- Input: "I moved to Portland"
- Extraction: `{summary: "User moved to Portland", intent: "correction", ...}`
- Embedding: `[0.23, -0.45, ...]` (1536-dim vector)
- Storage: FAISS index + metadata

### 2. Retrieval Flow (Diffusion)

```
Query → Embed → Seed Vector → kNN Search → Entropy Check
                                    ↓
                              High Entropy?
                                    ↓
                            Average Neighbors → New Vector → Loop
```

**Example**:
- Query: "Where do I live?"
- Hop 1: Find 10 similar memories (entropy = 1.2)
- Hop 2: Diffuse to neighbors, find more specific memories (entropy = 0.6)
- Return: Memories about location

### 3. Conflict Resolution

When user corrects information:

```python
# Old memory
{"summary": "User lives in Seattle", "deprecated": False}

# User says: "I moved to Portland"
# System detects intent="correction"

# Result:
Old: {"summary": "User lives in Seattle", "deprecated": True, "decay_rate": 0.9}
New: {"summary": "User moved to Portland", "deprecated": False, "decay_rate": 0.1}
```

---

## 📊 Performance

### Benchmarks (on M1 Mac, 10K memories)

| Metric | Value |
|--------|-------|
| Indexing Time | ~2.5s for 10K vectors |
| Retrieval Latency | ~15ms average |
| Diffusion Overhead | +10-30ms (1-3 hops) |
| Memory Usage | ~50MB for 10K NEPs |

### Scalability

- **FAISS**: Handles millions of vectors efficiently
- **Bulk Ingestion**: ~100-200 conversations/minute (OpenAI)
- **Ollama**: Slower (~20-50 conv/min) but free

---

## 🛠️ Development

### Adding New Intents

Edit `ingest.py` and `chat_graph.py`:

```python
# schema.py - add to intent field description
intent: str = Field(..., description="Intent: sharing_info, correction, query, preference, complaint")

# chat_graph.py - update router logic
if "complaint" in intents:
    return "handle_complaint"
```

### Custom Embeddings

Create your own embedder:

```python
# custom_embedder.py
class CustomEmbedder:
    def embed_query(self, text: str) -> List[float]:
        # Your embedding logic
        return [0.1] * 1536  # Must match dimension
```

### Extending the UI

Edit `ui/app.js` to add features:

```javascript
// Add new API endpoint
async function customFeature() {
    const response = await fetch('/api/custom', {
        method: 'POST',
        body: JSON.stringify({...})
    });
}
```

---

## 🐛 Troubleshooting

### Issue: "FAISS index dimension mismatch"

**Cause**: Switched between OpenAI (1536-dim) and Ollama (768-dim)

**Fix**:
```bash
rm data/index.faiss data/metadata.pkl
```

### Issue: "Ollama connection refused"

**Fix**:
```bash
# Start Ollama server
ollama serve

# Verify it's running
curl http://localhost:11434/api/tags
```

### Issue: "OpenAI API rate limit"

**Fix**: Use Ollama for bulk processing or reduce batch size:
```bash
python3 bulk_ingest_msc.py --batch-size 10 --max-samples 100
```

### Issue: "No memories retrieved"

**Check**:
```bash
# Verify memories exist
curl http://localhost:8000/health
# Should show: "memories_count": > 0

# Check FAISS index
ls -lh data/
# Should see index.faiss and metadata.pkl
```

---

## 📚 API Reference

### POST `/chat`

Chat with memory persistence.

**Request**:
```json
{
  "message": "What is my favorite food?",
  "session_id": "optional-session-id"
}
```

**Response**:
```json
{
  "response": "You love Italian food, especially from Mario's Restaurant.",
  "memories": [
    {
      "id": "uuid",
      "summary": "User prefers Italian food from Mario's",
      "confidence": 0.92,
      "intent": "preference",
      "source": "defusion"
    }
  ],
  "new_memory": null,
  "session_id": "uuid"
}
```

### POST `/query`

Retrieval-only (no memory storage).

**Request**:
```json
{
  "query": "information about Seattle"
}
```

**Response**:
```json
{
  "memories": [...],
  "count": 5
}
```

### POST `/ingest`

Store a memory without chat.

**Request**:
```json
{
  "text": "I graduated from Stanford in 2020"
}
```

**Response**:
```json
{
  "summary": "User graduated from Stanford in 2020",
  "entities": ["Stanford"],
  "intent": "sharing_info"
}
```

### POST `/ingest/bulk`

Start background bulk ingestion.

**Request**:
```json
{
  "dataset_name": "Anthropic/hh-rlhf",
  "max_samples": 1000,
  "batch_size": 100,
  "engine": "openai"
}
```

### GET `/ingest/status`

Get bulk ingestion progress.

**Response**:
```json
{
  "active": true,
  "status": "processing",
  "progress": {
    "total": 1000,
    "processed": 450,
    "successful": 440,
    "failed": 5,
    "skipped": 5
  },
  "start_time": "2025-11-22T12:00:00",
  "log": ["12:00:01 - Starting...", "12:00:05 - Processed 10/1000"]
}
```

---

## 🤝 Contributing

This is a research prototype. Key areas for improvement:

1. **Advanced Diffusion**: Experiment with different entropy thresholds and hop strategies
2. **Graph Relationships**: Utilize the extracted relationships for graph-based retrieval
3. **Temporal Decay**: Implement time-based memory decay using `decay_rate`
4. **Multi-modal**: Extend to images/audio embeddings
5. **Distributed**: Scale FAISS to multiple nodes

---

## 📄 License

MIT License - feel free to use for research or commercial projects.

---

## 🙏 Acknowledgments

- **LangGraph**: Orchestration framework
- **FAISS**: Vector similarity search
- **OpenAI**: GPT-4o-mini and embeddings
- **Ollama**: Local LLM inference
- **Anthropic**: HH-RLHF dataset for testing

---

## 📞 Support

For questions or issues:
1. Check the [Troubleshooting](#-troubleshooting) section
2. Review API logs: `tail -f uvicorn.log`
3. Test with minimal example (see Quick Start)

---

**Built with ❤️ for advanced RAG research**
