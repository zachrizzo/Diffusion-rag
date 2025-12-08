# Benchmark Methodology

## Overview

This benchmark suite evaluates Diffusion RAG against baseline methods across multiple dimensions:
- **Scale**: Performance from small (5K) to extra-large (8.8M) corpora
- **Multi-hop**: Ability to find connected evidence across documents
- **Domain**: Generalization across medical, financial, scientific fields
- **Noise**: Robustness to distractors, duplicates, and adversarial content
- **Memory**: Personalization via conversational context

---

## 1. Methods Compared

### A. Standard Vector Search (Baseline)
- **Mechanism**: Cosine similarity search using FAISS (HNSW index)
- **Role**: Industry standard for retrieval
- **Complexity**: O(log N)

### B. Global Graph RAG (Strong Baseline)
- **Mechanism**:
  1. Pre-computes global k-Nearest Neighbor graph (k=16) for entire dataset
  2. Calculates query-to-node similarity for all nodes
  3. Runs Personalized PageRank (PPR) over the global graph
- **Role**: Gold standard graph approach utilizing global structure
- **Complexity**: O(N + E) per query (expensive)

### C. Diffusion RAG (Our Method)
- **Mechanism**:
  1. Retrieves top-k candidates via vector search
  2. Builds local subgraph dynamically
  3. Runs entropy-guided probability diffusion to consensus
  4. Optionally incorporates user context for personalization
- **Role**: Efficient graph-based retrieval with personalization
- **Complexity**: O(k_candidates²) (efficient)

---

## 2. Dataset Suite

### Category 1: Scale Testing

| Dataset | Corpus Size | Queries | Source | Description |
|---------|-------------|---------|--------|-------------|
| SciFact | 5K | 300 | BeIR | Scientific claim verification |
| NFCorpus | 3.6K | 323 | BeIR | Medical/biomedical retrieval |
| FiQA | 57K | 648 | BeIR | Financial QA from StackExchange |
| Natural Questions | 2.6M | 3.5K | BeIR | Real Google queries + Wikipedia |
| HotpotQA | 5.2M | 7.4K | BeIR | Multi-hop reasoning |
| MS MARCO | 8.8M | 6.9K | BeIR | Industry standard passage retrieval |

### Category 2: Multi-Hop Reasoning

| Dataset | Description | Why Critical |
|---------|-------------|--------------|
| HotpotQA | 113K multi-hop questions | Tests finding connected evidence |
| 2WikiMultihopQA | Bridge entities across Wikipedia | Complex reasoning chains |
| MuSiQue | Multi-step compositional QA | Deep reasoning paths |

### Category 3: Domain-Specific

| Dataset | Domain | Tests |
|---------|--------|-------|
| NFCorpus | Medical | Healthcare terminology |
| TREC-COVID | Medical | COVID-19 scientific literature |
| FiQA | Finance | Financial reasoning |
| ArguAna | Arguments | Counter-argument retrieval |
| SciDocs | Scientific | Academic paper retrieval |
| Climate-FEVER | Climate | Fact verification |

### Category 4: Noise Robustness

| Noise Type | Description | Source |
|------------|-------------|--------|
| Distracting | Semantically similar but irrelevant | Magic Mushroom |
| Duplicate | Near-duplicate with minor variations | Custom |
| Counterfactual | Incorrect entity substitutions | RAG-Bench |
| Irrelevant | Completely off-topic passages | Custom |

### Category 5: Conversational Memory

| Dataset | Description | Tests |
|---------|-------------|-------|
| LoCoMo | 300-turn conversations, 9K tokens | Long-term conversational memory |
| ConvoMem | 75K QA pairs | User facts, preferences, temporal changes |

---

## 3. Evaluation Metrics

### Primary Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **Recall@K** | Fraction of relevant docs in top-K | 0-1 |
| **MRR** | Mean Reciprocal Rank of first relevant | 0-1 |
| **NDCG@K** | Position-weighted relevance score | 0-1 |
| **Latency** | Query response time (ms) | - |

### Diversity Metric
- **Diversity**: Average pairwise distance between retrieved results
- Used for duplicate/redundancy testing
- Higher = more varied results

### Noise-Specific Metrics
- **Noise Recall**: Fraction of noise in top-K (lower is better)
- **Signal-to-Noise Ratio**: Relevant / noise ratio (higher is better)
- **Degradation**: Recall drop vs clean baseline

### Context Improvement Metrics
- **Mean Improvement**: Average recall gain with context
- **% Improved**: Fraction of queries improved by context

---

## 4. Configuration

### Default Diffusion Parameters

```python
EGDConfig(
    init_K=48,           # Initial candidate pool
    T0=0.07,             # Initial temperature
    k_nn=16,             # Neighbors for local graph
    K_max=256,           # Max candidate pool
    T_max=3,             # Max annealing iterations
    tau_H=1.0,           # Entropy threshold
    alpha=0.5,           # Query similarity weight
    beta=0.35,           # Neighbor similarity weight
    gamma=0.15,          # User context weight
    lambda_p=0.4,        # Probability weight in score
    lambda_r=0.1,        # Recency weight in score
)
```

### Embedding Model
- **Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Source**: sentence-transformers
- **Normalization**: L2 normalized vectors

### Index Configuration
- **Type**: FAISS HNSW (Hierarchical Navigable Small World)
- **M**: 32 (connections per layer)
- **efSearch**: 64
- **efConstruction**: 200

---

## 5. Running Benchmarks

### Unified Runner
Use `benchmarks.run` to execute benchmarks. All presets use real academic datasets.

### Standard Academic Benchmark (Default)
```bash
python -m benchmarks.run --preset standard
```

### Multi-hop Focus
```bash
python -m benchmarks.run --preset multihop --limit 200
```

### Domain Generalization
```bash
python -m benchmarks.run --preset domain --limit 300
```

### Noise Robustness
```bash
python -m benchmarks.run --preset noise --limit 100
```

### Conversational Memory
```bash
python -m benchmarks.run --preset conversational --limit 100
```

### Full Comprehensive (hours)
```bash
python -m benchmarks.run --preset full
```

### Advanced Usage
For fine-grained control, run individual benchmark scripts:

```bash
# Specific datasets
python -m benchmarks.benchmark_diffusion --datasets hotpotqa nq --limit 50

# Specific noise types
python -m benchmarks.benchmark_noise --dataset scifact --noise-types distracting duplicate --noise-ratio 0.3
```

---

## 6. Presets

| Preset | Datasets | Purpose |
|--------|----------|---------|
| `standard` | scifact, nfcorpus, hotpotqa | Academic comparison (default) |
| `multihop` | hotpotqa, 2wikimultihop, musique | Connected evidence retrieval |
| `domain` | nfcorpus, fiqa, trec-covid, scidocs, arguana | Cross-domain generalization |
| `scale` | scifact → msmarco | Scaling behavior |
| `noise` | scifact, nfcorpus + noise injection | Robustness testing |
| `conversational` | locomo, convomem | Memory/personalization |
| `duplicate` | quora, dbpedia-entity | Redundancy handling |
| `fact` | scifact, fever, climate-fever | Verification |
| `full` | All major datasets | Comprehensive |
| `publication` | nq, hotpotqa, msmarco, scifact, nfcorpus, fiqa, fever, trec-covid | Paper-ready |

---

## 7. Output Formats

- **table**: Console-friendly text tables
- **json**: Machine-readable full results
- **csv**: Spreadsheet-compatible
- **markdown**: Documentation-ready
- **latex**: Paper-ready tables

---

## 8. Statistical Analysis

All benchmarks include:
- **95% Confidence Intervals** via t-distribution
- **Paired t-test** for method comparisons
- **Bonferroni correction** for multiple comparisons
- **Win/Loss counts** across datasets

---

## 9. Sources

### Benchmark Datasets
- [BeIR](https://github.com/beir-cellar/beir) - 18 IR datasets
- [HotpotQA](https://hotpotqa.github.io/) - Multi-hop QA
- [MS MARCO](https://microsoft.github.io/msmarco/) - Passage retrieval

### Specialized Benchmarks
- [RAGBench](https://arxiv.org/abs/2407.11005) - 100K industry examples
- [LoCoMo](https://arxiv.org/abs/2402.17753) - Long-term memory
- [Magic Mushroom](https://arxiv.org/abs/2506.03901) - Noise robustness
- [ConvoMem](https://arxiv.org/abs/2511.10523) - Conversational memory

### Evaluation Frameworks
- [RAGAS](https://docs.ragas.io/) - RAG evaluation metrics
- [TREC 2024 RAG](https://trec-rag.github.io/) - Official TREC track
