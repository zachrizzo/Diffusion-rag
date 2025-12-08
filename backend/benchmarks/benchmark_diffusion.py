"""
Comprehensive Diffusion RAG Benchmark Suite

Compares three retrieval methods:
1. Baseline: Standard vector search (FAISS HNSW)
2. Global Graph RAG: Full k-NN graph with Personalized PageRank
3. Diffusion RAG: Entropy-guided probability diffusion (our method)

Supports multiple datasets via presets:
- quick: scifact, nfcorpus (2-3 minutes)
- standard: nq, hotpotqa, msmarco, scifact
- multihop: hotpotqa, 2wikimultihop, musique
- domain: nfcorpus, fiqa, trec-covid, scidocs
- full: comprehensive benchmark suite
"""
import argparse
import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import sparse
from sknetwork.ranking import PageRank as SkPageRank

from diffusion_memory import EGDConfig, MemoryItem, MemoryStore, entropy_guided_retrieval

from .dataset_loaders import inject_noise, load_dataset
from .dataset_registry import (
    PRESETS,
    get_dataset_info,
    get_preset_datasets,
    get_size_limits,
    list_all_datasets,
    list_all_presets,
)
from .report import BenchmarkResults, generate_table_report, save_report

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def set_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


# =============================================================================
# Metrics
# =============================================================================

def calculate_recall(retrieved: List[str], relevant: Set[str], k: int = 8) -> float:
    """Calculate Recall@K."""
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / len(relevant)


def calculate_mrr(retrieved: List[str], relevant: Set[str]) -> float:
    """Calculate Mean Reciprocal Rank."""
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def calculate_ndcg(retrieved: List[str], relevant: Set[str], k: int = 8) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at K.

    NDCG measures ranking quality with position-weighted relevance.
    """
    if not relevant:
        return 0.0

    # DCG: sum of relevance / log2(position + 2)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant:
            dcg += 1.0 / np.log2(i + 2)

    # IDCG: ideal DCG (all relevant docs at top)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))

    return dcg / idcg if idcg > 0 else 0.0


def calculate_diversity(vectors: List[np.ndarray]) -> float:
    """
    Calculate result diversity (average pairwise distance).

    Higher diversity means more varied results, useful for duplicate handling tests.
    """
    if len(vectors) < 2:
        return 1.0

    # Normalize vectors
    vectors = np.array(vectors)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1)
    vectors = vectors / norms

    # Average pairwise distance (1 - cosine similarity)
    n = len(vectors)
    total_dist = 0.0
    count = 0

    for i in range(n):
        for j in range(i + 1, n):
            sim = np.dot(vectors[i], vectors[j])
            total_dist += (1.0 - sim)
            count += 1

    return total_dist / count if count > 0 else 1.0


def calculate_hop_recall(
    retrieved: List[str],
    hop_chains: Optional[List[List[str]]] = None
) -> float:
    """
    Calculate multi-hop recall: checks if all hops in reasoning chains are retrieved.

    Args:
        retrieved: List of retrieved document IDs
        hop_chains: List of reasoning chains, each chain is a list of required doc IDs

    Returns:
        Fraction of complete chains retrieved
    """
    if not hop_chains:
        return 0.0

    retrieved_set = set(retrieved)
    complete_chains = 0

    for chain in hop_chains:
        if all(doc_id in retrieved_set for doc_id in chain):
            complete_chains += 1

    return complete_chains / len(hop_chains)


# =============================================================================
# Graph RAG Baseline (using scikit-network - standard library)
# =============================================================================

class GraphRAG:
    """
    Standard Graph RAG baseline using scikit-network.
    
    Uses the well-established scikit-network library for graph algorithms,
    ensuring a proper, reproducible baseline comparison.
    
    Implementation:
    1. Build k-NN similarity graph as sparse adjacency matrix
    2. Run Personalized PageRank using scikit-network
    3. Combine graph scores with query similarity
    """

    def __init__(self, store: MemoryStore, k: int = 16):
        self.store = store
        self.k = k
        self.adjacency: Optional[sparse.csr_matrix] = None
        self.nodes: List[MemoryItem] = []
        self.vectors: Optional[np.ndarray] = None
        self.pagerank = SkPageRank(damping_factor=0.85)  # Standard damping factor

    def build_graph(self, user_id: str) -> None:
        """Build the global k-NN graph as sparse matrix."""
        logger.info("Building Graph (scikit-network)...")
        self.nodes = self.store.list_by_user(user_id)
        if not self.nodes:
            return

        n = len(self.nodes)
        self.vectors = np.array([np.array(item.vector) for item in self.nodes], dtype=np.float32)
        
        # Normalize vectors for cosine similarity
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1)
        self.vectors = self.vectors / norms

        # Build sparse k-NN adjacency matrix
        # Use batched computation for memory efficiency
        rows, cols, data = [], [], []
        batch_size = 1000
        
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_sims = self.vectors[start:end] @ self.vectors.T
            
            for i, global_i in enumerate(range(start, end)):
                sims = batch_sims[i].copy()
                sims[global_i] = -1  # No self-loops
                
                # Get top-k neighbors
                if len(sims) > self.k:
                    top_k_idx = np.argpartition(sims, -self.k)[-self.k:]
                else:
                    top_k_idx = np.arange(len(sims))
                
                for j in top_k_idx:
                    w = float(sims[j])
                    if w > 0.1:  # Similarity threshold
                        rows.append(global_i)
                        cols.append(j)
                        data.append(w)

        # Create sparse adjacency matrix
        self.adjacency = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
        
        # Make symmetric (undirected graph)
        self.adjacency = (self.adjacency + self.adjacency.T) / 2
        
        num_edges = self.adjacency.nnz // 2
        logger.info(f"Graph built: {n} nodes, {num_edges} edges (scikit-network)")

    def search(
        self,
        query_text: str,
        top_k: int = 8,
        query_vector: Optional[List[float]] = None,
    ) -> List[Tuple[MemoryItem, float]]:
        """Search using Personalized PageRank from scikit-network."""
        if self.adjacency is None or self.vectors is None:
            return []

        # Get query vector
        if query_vector is not None:
            q_vec = np.array(query_vector, dtype=np.float32)
        else:
            q_vec = np.array(self.store.embedder.embed(query_text), dtype=np.float32)
        
        # Normalize query
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        # Compute query-document similarities
        query_sims = self.vectors @ q_vec

        # Create personalization vector (seeds)
        # Use top-30 most similar as seeds
        n_seeds = min(30, len(query_sims))
        top_seed_idx = np.argpartition(query_sims, -n_seeds)[-n_seeds:]
        
        seeds = np.zeros(len(self.nodes), dtype=np.float32)
        for idx in top_seed_idx:
            if query_sims[idx] > 0:
                seeds[idx] = query_sims[idx]
        
        # Normalize seeds
        seed_sum = seeds.sum()
        if seed_sum > 0:
            seeds = seeds / seed_sum
        else:
            return []

        # Run Personalized PageRank using scikit-network
        try:
            # scikit-network API: fit(adjacency, seeds) then get .scores_
            self.pagerank.fit(self.adjacency, seeds)
            pr_scores = self.pagerank.scores_
        except Exception as e:
            logger.warning(f"PageRank failed: {e}")
            # Fallback to pure similarity
            pr_scores = np.zeros(len(self.nodes))

        # Combine PageRank with query similarity
        # 60% similarity + 40% graph structure (scaled)
        pr_max = pr_scores.max() if pr_scores.max() > 0 else 1
        pr_normalized = pr_scores / pr_max
        
        combined_scores = 0.6 * query_sims + 0.4 * pr_normalized

        # Get top-k results
        top_indices = np.argsort(combined_scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append((self.nodes[idx], float(combined_scores[idx])))

        return results


# Alias for backwards compatibility
GlobalGraphRAG = GraphRAG


# =============================================================================
# Main Benchmark Runner
# =============================================================================

def run_benchmark(
    dataset_name: str,
    passages: Dict[str, str],
    queries: Dict[str, Dict],
    store_path: Path,
    limit_queries: int = 50,
    max_docs: int = 5000,
    top_k: int = 8,
    user_context: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, List[float]]]]:
    """
    Run benchmark on a single dataset.

    Args:
        dataset_name: Name of the dataset
        passages: Dict of passage_id -> text
        queries: Dict of query_id -> {query_text, relevant_passage_ids}
        store_path: Path to SQLite database
        limit_queries: Max queries to run
        max_docs: Max documents to ingest
        top_k: Number of results to retrieve
        user_context: Optional user context for diffusion

    Returns:
        Tuple of (final_metrics, raw_results)
    """
    # Setup Store
    store = MemoryStore(db_path=store_path)
    store.reset()

    logger.info(f"[{dataset_name}] Ingesting {min(len(passages), max_docs)} passages...")
    start_ingest = time.time()

    USER_ID = f"bench_{dataset_name}"

    # Prepare all memories for batch ingestion
    memories_to_ingest = []
    count = 0
    for pid, text in passages.items():
        if count >= max_docs:
            logger.warning(f"[{dataset_name}] Truncating document ingestion at {max_docs}")
            break

        mem = MemoryItem(
            id=pid,
            user_id=USER_ID,
            timestamp=datetime.now(timezone.utc),
            last_accessed=datetime.now(timezone.utc),
            content=text
        )
        memories_to_ingest.append(mem)
        count += 1

    # Batch upsert - this computes embeddings in batches (MUCH faster!)
    store.upsert_batch(memories_to_ingest, batch_size=128, show_progress=True)

    logger.info(f"Ingestion took {time.time() - start_ingest:.2f}s")

    # Build Global Graph RAG baseline
    global_graph = GlobalGraphRAG(store, k=16)
    t0 = time.time()
    global_graph.build_graph(USER_ID)
    logger.info(f"Global Graph Build took {time.time() - t0:.2f}s")

    # Initialize results storage
    results: Dict[str, Dict[str, List[float]]] = {
        "baseline": {"recall": [], "mrr": [], "ndcg": [], "latency": [], "diversity": []},
        "global_graph": {"recall": [], "mrr": [], "ndcg": [], "latency": [], "diversity": []},
        "diffusion": {"recall": [], "mrr": [], "ndcg": [], "latency": [], "diversity": []},
    }

    # Run queries
    logger.info(f"[{dataset_name}] Running {min(limit_queries, len(queries))} queries...")
    query_items = list(queries.items())[:limit_queries]

    # Pre-compute all query embeddings in batch (big speedup!)
    logger.info(f"[{dataset_name}] Pre-computing query embeddings...")
    query_texts = [q_data['query_text'] for _, q_data in query_items]
    query_embeddings = store.embedder.embed_many(query_texts, batch_size=64, show_progress=True)
    query_embedding_map = {qid: emb for (qid, _), emb in zip(query_items, query_embeddings)}

    for i, (qid, q_data) in enumerate(query_items):
        query_text = q_data['query_text']
        relevant_ids = set(map(str, q_data['relevant_passage_ids']))

        # Filter to passages that were actually ingested
        relevant_ids = {rid for rid in relevant_ids if rid in passages}
        
        # If no relevant docs found and we're not in the specific GraphRAG dataset (which has no labels), skip
        if not relevant_ids and dataset_name != "kevin_scott_podcast":
            continue

        # Use pre-computed embedding
        q_vec = query_embedding_map[qid]

        # --- Baseline (Vector Search) ---
        t0 = time.time()
        baseline_hits = store.search(user_id=USER_ID, query_vector=q_vec, top_k=top_k)
        t_baseline = time.time() - t0

        baseline_ids = [item[0].id for item in baseline_hits]
        baseline_vectors = [np.array(item[0].vector) for item in baseline_hits if item[0].vector]

        results["baseline"]["latency"].append(t_baseline)
        if relevant_ids:
            results["baseline"]["recall"].append(calculate_recall(baseline_ids, relevant_ids, top_k))
            results["baseline"]["mrr"].append(calculate_mrr(baseline_ids, relevant_ids))
            results["baseline"]["ndcg"].append(calculate_ndcg(baseline_ids, relevant_ids, top_k))
        results["baseline"]["diversity"].append(calculate_diversity(baseline_vectors))

        # --- Global Graph RAG ---
        t0 = time.time()
        graph_hits = global_graph.search(query_text, top_k=top_k, query_vector=q_vec)
        t_graph = time.time() - t0

        graph_ids = [item[0].id for item in graph_hits]
        graph_vectors = [np.array(item[0].vector) for item in graph_hits if item[0].vector]

        results["global_graph"]["latency"].append(t_graph)
        if relevant_ids:
            results["global_graph"]["recall"].append(calculate_recall(graph_ids, relevant_ids, top_k))
            results["global_graph"]["mrr"].append(calculate_mrr(graph_ids, relevant_ids))
            results["global_graph"]["ndcg"].append(calculate_ndcg(graph_ids, relevant_ids, top_k))
        results["global_graph"]["diversity"].append(calculate_diversity(graph_vectors))

        # --- Diffusion RAG ---
        t0 = time.time()
        diffusion_hits = entropy_guided_retrieval(
            store=store,
            user_id=USER_ID,
            query=query_text,
            top_m=top_k,
            user_context=user_context,
            query_vector=q_vec,  # Use pre-computed embedding
        )
        t_diffusion = time.time() - t0

        if i == 0:
            logger.info(f"Query 0: {query_text}")
            logger.info(f"Top Result (Diffusion): {diffusion_hits[0].item.content[:200]}..." if diffusion_hits else "No results")

        diffusion_ids = [hit.item.id for hit in diffusion_hits]
        diffusion_vectors = [np.array(hit.item.vector) for hit in diffusion_hits if hit.item.vector]

        results["diffusion"]["latency"].append(t_diffusion)
        if relevant_ids:
            results["diffusion"]["recall"].append(calculate_recall(diffusion_ids, relevant_ids, top_k))
            results["diffusion"]["mrr"].append(calculate_mrr(diffusion_ids, relevant_ids))
            results["diffusion"]["ndcg"].append(calculate_ndcg(diffusion_ids, relevant_ids, top_k))
        results["diffusion"]["diversity"].append(calculate_diversity(diffusion_vectors))

        if (i + 1) % 20 == 0:
            logger.info(f"Processed {i + 1}/{len(query_items)} queries")

    # Calculate final metrics
    final_metrics: Dict[str, Dict[str, float]] = {}
    for method in results:
        final_metrics[method] = {
            metric: float(np.mean(values)) if values else 0.0
            for metric, values in results[method].items()
        }

    return final_metrics, results


def print_results_table(dataset_name: str, metrics: Dict[str, Dict[str, float]]) -> None:
    """Print results in a formatted table."""
    print(f"\nResults for {dataset_name}:")
    print(f"{'Method':<15} | {'Recall@8':<10} | {'MRR':<10} | {'NDCG':<10} | {'Diversity':<10} | {'Latency(ms)':<12}")
    print("-" * 80)

    for method in ["baseline", "global_graph", "diffusion"]:
        if method not in metrics:
            continue
        r = metrics[method]
        recall = r.get('recall', 0) * 100
        mrr = r.get('mrr', 0)
        ndcg = r.get('ndcg', 0)
        diversity = r.get('diversity', 0)
        latency = r.get('latency', 0) * 1000

        print(f"{method.capitalize():<15} | {recall:>8.2f}% | {mrr:>8.4f} | {ndcg:>8.4f} | {diversity:>8.4f} | {latency:>10.1f}")


# =============================================================================
# CLI
# =============================================================================

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run Diffusion RAG Benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick validation (2-3 minutes)
  python -m benchmarks.benchmark_diffusion --preset quick --limit 100

  # Standard academic benchmark
  python -m benchmarks.benchmark_diffusion --preset standard --limit 500

  # Specific datasets
  python -m benchmarks.benchmark_diffusion --datasets scifact nfcorpus hotpotqa

  # Full benchmark with JSON output
  python -m benchmarks.benchmark_diffusion --preset full --output-format json

Available presets: """ + ", ".join(list_all_presets())
    )

    # Dataset selection
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument(
        "--datasets",
        nargs="+",
        help="List of datasets to run (e.g., scifact nfcorpus hotpotqa)"
    )
    dataset_group.add_argument(
        "--preset",
        choices=list_all_presets(),
        help="Use a predefined dataset preset"
    )

    # Benchmark parameters
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent.parent / "data",
                        help="Directory for dataset storage")
    parser.add_argument("--limit", type=int, default=50,
                        help="Number of queries to run per dataset")
    parser.add_argument("--max-docs", type=int, default=None,
                        help="Maximum documents to ingest (default: based on dataset size)")
    parser.add_argument("--top-k", type=int, default=8,
                        help="Number of results to retrieve")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    # Noise injection
    parser.add_argument("--inject-noise", choices=["distracting", "duplicate", "counterfactual", "irrelevant"],
                        help="Inject noise into the corpus for robustness testing")
    parser.add_argument("--noise-ratio", type=float, default=0.3,
                        help="Ratio of noise to inject (0.0-1.0)")

    # Output options
    parser.add_argument("--output-format", choices=["table", "json", "csv", "markdown", "all"],
                        default="table", help="Output format for results")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory to save reports (default: data/reports)")

    # Utility
    parser.add_argument("--list-datasets", action="store_true",
                        help="List all available datasets and exit")
    parser.add_argument("--list-presets", action="store_true",
                        help="List all available presets and exit")

    args = parser.parse_args()

    # Handle utility commands
    if args.list_datasets:
        print("Available datasets:")
        for name in list_all_datasets():
            info = get_dataset_info(name)
            print(f"  {name:<20} - {info.get('name', name)} ({info.get('size', 'unknown')} size)")
        return

    if args.list_presets:
        print("Available presets:")
        for preset_name in list_all_presets():
            datasets = get_preset_datasets(preset_name)
            print(f"  {preset_name:<15} - {', '.join(datasets)}")
        return

    # Determine datasets to run
    if args.preset:
        datasets = get_preset_datasets(args.preset)
    elif args.datasets:
        datasets = args.datasets
    else:
        datasets = ["local", "scifact"]  # Default

    set_seeds(args.seed)

    # Initialize results container
    benchmark_results = BenchmarkResults()
    overall_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}

    # Run benchmarks
    for ds_name in datasets:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running Benchmark on: {ds_name}")
        logger.info(f"{'='*60}")

        # Load dataset
        try:
            passages, queries = load_dataset(
                ds_name,
                args.data_dir,
                max_docs=args.max_docs,
                max_queries=args.limit * 2  # Load extra for filtering
            )
        except Exception as e:
            logger.error(f"Failed to load {ds_name}: {e}")
            continue

        if not passages:
            logger.warning(f"Skipping {ds_name} (no data loaded)")
            continue

        # Inject noise if requested
        if args.inject_noise:
            passages, queries = inject_noise(
                passages, queries,
                noise_type=args.inject_noise,
                noise_ratio=args.noise_ratio,
                seed=args.seed
            )

        # Determine max docs
        if args.max_docs:
            max_docs = args.max_docs
        else:
            try:
                info = get_dataset_info(ds_name)
                limits = get_size_limits(info.get("size", "medium"))
                max_docs = limits["max_docs"]
            except Exception:
                max_docs = 5000

        # Run benchmark
        db_path = args.data_dir / f"benchmark_{ds_name}.db"
        metrics, raw_results = run_benchmark(
            dataset_name=ds_name,
            passages=passages,
            queries=queries,
            store_path=db_path,
            limit_queries=args.limit,
            max_docs=max_docs,
            top_k=args.top_k,
        )

        overall_metrics[ds_name] = metrics

        # Add to results container
        for method in ["baseline", "global_graph", "diffusion"]:
            if method in raw_results:
                benchmark_results.add_dataset_results(
                    dataset_name=ds_name,
                    method=method,
                    recall_scores=raw_results[method]["recall"],
                    mrr_scores=raw_results[method]["mrr"],
                    latencies=raw_results[method]["latency"],
                    ndcg_scores=raw_results[method]["ndcg"],
                    diversity_scores=raw_results[method]["diversity"],
                )

        # Print immediate results
        print_results_table(ds_name, metrics)

    # Generate final report
    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)

    # Output based on format
    if args.output_format == "table":
        print(generate_table_report(benchmark_results))
    elif args.output_format in ["json", "csv", "markdown", "all"]:
        output_dir = args.output_dir or (args.data_dir / "reports")
        formats = ["table", "json", "csv", "markdown"] if args.output_format == "all" else [args.output_format]
        saved = save_report(benchmark_results, output_dir, formats)
        print(f"\nReports saved to: {output_dir}")
        for fmt, path in saved.items():
            print(f"  - {fmt}: {path}")


if __name__ == "__main__":
    main()
