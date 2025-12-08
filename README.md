# Diffusion RAG

Entropy-Guided Diffusion for Retrieval Augmented Generation.

A novel retrieval system that uses entropy-guided probability diffusion for memory retrieval with user context personalization. It treats retrieval as a diffusion process over a dynamically constructed local graph, offering a middle ground between simple vector search and expensive global graph methods.

## Features

- **Entropy-Guided Retrieval**: Uses probability diffusion to find relevant information, filtering out noise.
- **Dynamic Local Graphs**: No need to maintain a heavy global graph; relationships are computed on the fly.
- **Memory Decay**: Memories fade over time unless accessed, mimicking human memory.
- **User Context**: Retrieval is personalized based on user history and context.

## Architecture

- `backend/diffusion_memory/`: Core library for diffusion retrieval, storage, and models.
- `backend/app/`: FastAPI service.
- `backend/benchmarks/`: Comprehensive benchmark suite (Scale, Multi-hop, Noise, Conversational).
- `backend/tests/`: Unit tests.

## Quickstart

1.  **Install**:
    ```bash
    cd backend
    pip install -e .[benchmarks,dev]
    ```

2.  **Run Service**:
    ```bash
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
    ```

3.  **Run Benchmarks**:
    ```bash
    # Standard academic benchmarks (SciFact, NFCorpus, HotpotQA)
    python -m benchmarks.run --preset standard
    
    # Multi-hop reasoning benchmarks
    python -m benchmarks.run --preset multihop --limit 100
    
    # Full comprehensive suite
    python -m benchmarks.run --preset full
    ```

## Documentation

See `docs/Method.md` for algorithm details.
