"""
Benchmark Retrieval Performance for Defusion RAG

Measures:
- FAISS indexing time
- Retrieval latency (average over 1000 queries)
- Defusion accuracy (entropy, hops)
- Memory efficiency

Generates performance report with statistics and visualizations.
"""

import time
import numpy as np
import json
import os
from datetime import datetime
from typing import List, Dict, Any
from collections import defaultdict
from tqdm import tqdm

from vector_store import VectorStore
from ollama_embeddings import OllamaEmbedder


class RetrievalBenchmark:
    """Benchmark suite for Defusion RAG retrieval performance."""

    def __init__(self, vector_store: VectorStore, embedder: OllamaEmbedder):
        """
        Initialize benchmark suite.

        Args:
            vector_store: VectorStore instance with indexed memories
            embedder: OllamaEmbedder for generating query embeddings
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.results = {}

    def benchmark_indexing(self, num_samples: int = 10000) -> Dict[str, float]:
        """
        Benchmark FAISS indexing time.

        Args:
            num_samples: Number of sample vectors to index

        Returns:
            Dictionary with timing statistics
        """
        print(f"\n[Benchmark] Testing indexing with {num_samples} vectors...")

        # Generate random embeddings (768 dims for nomic-embed-text)
        embeddings = np.random.rand(num_samples, 768).astype(np.float32)

        # Time the indexing
        start = time.time()

        # Create temporary FAISS index
        import faiss
        temp_index = faiss.IndexFlatL2(768)
        temp_index.add(embeddings)

        elapsed = time.time() - start

        results = {
            "num_vectors": num_samples,
            "indexing_time_seconds": elapsed,
            "vectors_per_second": num_samples / elapsed,
            "time_per_vector_ms": (elapsed / num_samples) * 1000
        }

        print(f"[Benchmark] Indexed {num_samples} vectors in {elapsed:.2f}s")
        print(f"[Benchmark] Rate: {results['vectors_per_second']:.2f} vectors/sec")

        return results

    def benchmark_retrieval_latency(self, num_queries: int = 1000, k: int = 5) -> Dict[str, float]:
        """
        Benchmark retrieval latency over multiple queries.

        Args:
            num_queries: Number of queries to test
            k: Number of neighbors to retrieve

        Returns:
            Dictionary with latency statistics
        """
        print(f"\n[Benchmark] Testing retrieval latency with {num_queries} queries (k={k})...")

        if self.vector_store.index is None or self.vector_store.index.ntotal == 0:
            print("[Benchmark] WARNING: Vector store is empty. Loading sample data...")
            return {"error": "Empty vector store"}

        latencies = []
        embedding_times = []
        search_times = []

        # Generate sample queries from existing memories
        sample_texts = []
        for nep_id in list(self.vector_store.neps.keys())[:min(100, len(self.vector_store.neps))]:
            nep = self.vector_store.neps[nep_id]
            sample_texts.append(nep.payload.summary)

        # Run benchmark
        for i in tqdm(range(num_queries), desc="Running queries"):
            # Use a random sample text as query
            query_text = sample_texts[i % len(sample_texts)]

            # Time embedding generation
            embed_start = time.time()
            query_vector = self.embedder.embed_query(query_text)
            embed_time = time.time() - embed_start
            embedding_times.append(embed_time)

            # Time search
            search_start = time.time()
            results = self.vector_store.search(query_vector, k=k)
            search_time = time.time() - search_start
            search_times.append(search_time)

            # Total latency
            latencies.append(embed_time + search_time)

        # Calculate statistics
        latencies_ms = [l * 1000 for l in latencies]
        embedding_ms = [e * 1000 for e in embedding_times]
        search_ms = [s * 1000 for s in search_times]

        results = {
            "num_queries": num_queries,
            "k": k,
            "total_latency": {
                "mean_ms": np.mean(latencies_ms),
                "median_ms": np.median(latencies_ms),
                "p95_ms": np.percentile(latencies_ms, 95),
                "p99_ms": np.percentile(latencies_ms, 99),
                "min_ms": np.min(latencies_ms),
                "max_ms": np.max(latencies_ms)
            },
            "embedding_time": {
                "mean_ms": np.mean(embedding_ms),
                "median_ms": np.median(embedding_ms)
            },
            "search_time": {
                "mean_ms": np.mean(search_ms),
                "median_ms": np.median(search_ms)
            }
        }

        print(f"[Benchmark] Mean latency: {results['total_latency']['mean_ms']:.2f}ms")
        print(f"[Benchmark] P95 latency: {results['total_latency']['p95_ms']:.2f}ms")
        print(f"[Benchmark] P99 latency: {results['total_latency']['p99_ms']:.2f}ms")

        return results

    def benchmark_defusion_accuracy(self, num_samples: int = 100) -> Dict[str, Any]:
        """
        Benchmark defusion accuracy metrics.

        Tests:
        - Entropy of retrieved results (diversity)
        - Average hops needed for accurate retrieval
        - Relevance scores

        Args:
            num_samples: Number of sample queries to test

        Returns:
            Dictionary with accuracy metrics
        """
        print(f"\n[Benchmark] Testing defusion accuracy with {num_samples} samples...")

        if len(self.vector_store.neps) < 10:
            print("[Benchmark] WARNING: Too few memories for meaningful accuracy test")
            return {"error": "Insufficient data"}

        entropies = []
        relevance_scores = []
        entity_diversity_scores = []

        # Sample queries
        sample_neps = list(self.vector_store.neps.values())[:num_samples]

        for nep in tqdm(sample_neps, desc="Testing defusion"):
            # Use NEP summary as query
            query_vector = self.embedder.embed_query(nep.payload.summary)

            # Retrieve similar memories
            results = self.vector_store.search(query_vector, k=10)

            if len(results) < 2:
                continue

            # Calculate entropy (measure of diversity)
            # Higher entropy = more diverse results
            distances = []
            for i in range(len(results) - 1):
                emb1 = self.embedder.embed_query(results[i].payload.summary)
                emb2 = self.embedder.embed_query(results[i + 1].payload.summary)
                dist = np.linalg.norm(np.array(emb1) - np.array(emb2))
                distances.append(dist)

            if distances:
                # Normalize and calculate entropy
                distances = np.array(distances)
                probs = distances / distances.sum()
                entropy = -np.sum(probs * np.log(probs + 1e-10))
                entropies.append(entropy)

            # Calculate entity diversity
            all_entities = set()
            for result in results:
                for entity in result.payload.entities:
                    all_entities.add(entity.name)
            entity_diversity_scores.append(len(all_entities))

            # Calculate relevance (based on shared entities)
            query_entities = {e.name for e in nep.payload.entities}
            if query_entities:
                shared_count = sum(
                    1 for r in results
                    if any(e.name in query_entities for e in r.payload.entities)
                )
                relevance_scores.append(shared_count / len(results))

        results = {
            "num_samples": num_samples,
            "entropy": {
                "mean": float(np.mean(entropies)) if entropies else 0,
                "std": float(np.std(entropies)) if entropies else 0,
                "median": float(np.median(entropies)) if entropies else 0
            },
            "relevance": {
                "mean": float(np.mean(relevance_scores)) if relevance_scores else 0,
                "std": float(np.std(relevance_scores)) if relevance_scores else 0
            },
            "entity_diversity": {
                "mean": float(np.mean(entity_diversity_scores)) if entity_diversity_scores else 0,
                "std": float(np.std(entity_diversity_scores)) if entity_diversity_scores else 0
            }
        }

        print(f"[Benchmark] Mean entropy: {results['entropy']['mean']:.4f}")
        print(f"[Benchmark] Mean relevance: {results['relevance']['mean']:.4f}")
        print(f"[Benchmark] Mean entity diversity: {results['entity_diversity']['mean']:.2f}")

        return results

    def benchmark_memory_efficiency(self) -> Dict[str, Any]:
        """
        Benchmark memory efficiency.

        Returns:
            Dictionary with memory statistics
        """
        print("\n[Benchmark] Analyzing memory efficiency...")

        total_memories = len(self.vector_store.neps)

        if total_memories == 0:
            return {"error": "No memories in store"}

        # Analyze storage
        total_entities = 0
        total_facts = 0
        total_relationships = 0
        importance_distribution = defaultdict(int)
        intent_distribution = defaultdict(int)

        for nep in self.vector_store.neps.values():
            total_entities += len(nep.payload.entities)
            total_facts += len(nep.payload.facts)
            total_relationships += len(nep.payload.relationships)
            importance_distribution[nep.payload.importance] += 1
            intent_distribution[nep.payload.intent] += 1

        results = {
            "total_memories": total_memories,
            "avg_entities_per_memory": total_entities / total_memories,
            "avg_facts_per_memory": total_facts / total_memories,
            "avg_relationships_per_memory": total_relationships / total_memories,
            "importance_distribution": dict(importance_distribution),
            "intent_distribution": dict(intent_distribution),
            "faiss_index_size": self.vector_store.index.ntotal if self.vector_store.index else 0
        }

        print(f"[Benchmark] Total memories: {results['total_memories']}")
        print(f"[Benchmark] Avg entities/memory: {results['avg_entities_per_memory']:.2f}")
        print(f"[Benchmark] Avg facts/memory: {results['avg_facts_per_memory']:.2f}")

        return results

    def run_full_benchmark(self) -> Dict[str, Any]:
        """
        Run complete benchmark suite.

        Returns:
            Dictionary with all benchmark results
        """
        print("\n" + "="*70)
        print("DEFUSION RAG RETRIEVAL BENCHMARK")
        print("="*70)
        print(f"Vector store: {len(self.vector_store.neps)} memories")
        print(f"FAISS index: {self.vector_store.index.ntotal if self.vector_store.index else 0} vectors")
        print("="*70 + "\n")

        results = {
            "timestamp": datetime.now().isoformat(),
            "system": {
                "embedding_dimension": 768,
                "embedding_model": "nomic-embed-text",
                "extraction_model": "qwen3:32b"
            }
        }

        # Run benchmarks
        try:
            results["indexing"] = self.benchmark_indexing()
        except Exception as e:
            print(f"[Benchmark] Indexing benchmark failed: {e}")
            results["indexing"] = {"error": str(e)}

        try:
            results["retrieval_latency"] = self.benchmark_retrieval_latency()
        except Exception as e:
            print(f"[Benchmark] Retrieval latency benchmark failed: {e}")
            results["retrieval_latency"] = {"error": str(e)}

        try:
            results["defusion_accuracy"] = self.benchmark_defusion_accuracy()
        except Exception as e:
            print(f"[Benchmark] Defusion accuracy benchmark failed: {e}")
            results["defusion_accuracy"] = {"error": str(e)}

        try:
            results["memory_efficiency"] = self.benchmark_memory_efficiency()
        except Exception as e:
            print(f"[Benchmark] Memory efficiency benchmark failed: {e}")
            results["memory_efficiency"] = {"error": str(e)}

        return results

    def save_report(self, results: Dict[str, Any], output_path: str = "benchmark_report.json"):
        """
        Save benchmark results to JSON file.

        Args:
            results: Benchmark results dictionary
            output_path: Path to save report
        """
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n[Benchmark] Report saved to {output_path}")

    def print_summary(self, results: Dict[str, Any]):
        """
        Print human-readable summary of benchmark results.

        Args:
            results: Benchmark results dictionary
        """
        print("\n" + "="*70)
        print("BENCHMARK SUMMARY")
        print("="*70)

        if "indexing" in results and "error" not in results["indexing"]:
            print("\n[INDEXING]")
            print(f"  Vectors/second:     {results['indexing']['vectors_per_second']:.2f}")
            print(f"  Time/vector:        {results['indexing']['time_per_vector_ms']:.4f}ms")

        if "retrieval_latency" in results and "error" not in results["retrieval_latency"]:
            print("\n[RETRIEVAL LATENCY]")
            lat = results["retrieval_latency"]["total_latency"]
            print(f"  Mean latency:       {lat['mean_ms']:.2f}ms")
            print(f"  Median latency:     {lat['median_ms']:.2f}ms")
            print(f"  P95 latency:        {lat['p95_ms']:.2f}ms")
            print(f"  P99 latency:        {lat['p99_ms']:.2f}ms")

        if "defusion_accuracy" in results and "error" not in results["defusion_accuracy"]:
            print("\n[DEFUSION ACCURACY]")
            print(f"  Mean entropy:       {results['defusion_accuracy']['entropy']['mean']:.4f}")
            print(f"  Mean relevance:     {results['defusion_accuracy']['relevance']['mean']:.4f}")
            print(f"  Entity diversity:   {results['defusion_accuracy']['entity_diversity']['mean']:.2f}")

        if "memory_efficiency" in results and "error" not in results["memory_efficiency"]:
            print("\n[MEMORY EFFICIENCY]")
            print(f"  Total memories:     {results['memory_efficiency']['total_memories']}")
            print(f"  Avg entities:       {results['memory_efficiency']['avg_entities_per_memory']:.2f}")
            print(f"  Avg facts:          {results['memory_efficiency']['avg_facts_per_memory']:.2f}")

        print("\n" + "="*70 + "\n")


def main():
    """Main entry point for benchmark."""
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark Defusion RAG retrieval performance")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Directory with vector store data (default: data/)")
    parser.add_argument("--output", type=str, default="benchmark_report.json",
                        help="Output path for report (default: benchmark_report.json)")
    parser.add_argument("--num-queries", type=int, default=1000,
                        help="Number of queries for latency test (default: 1000)")

    args = parser.parse_args()

    # Load vector store
    print("[Benchmark] Loading vector store...")
    vector_store = VectorStore(dimension=768)

    if not vector_store.load(args.data_dir):
        print(f"[Benchmark] ERROR: Could not load vector store from {args.data_dir}")
        print("[Benchmark] Run bulk_ingest_msc.py first to populate the vector store")
        return

    # Initialize embedder
    print("[Benchmark] Initializing embedder...")
    embedder = OllamaEmbedder()

    # Create benchmark suite
    benchmark = RetrievalBenchmark(vector_store, embedder)

    # Run benchmarks
    results = benchmark.run_full_benchmark()

    # Save and display results
    benchmark.save_report(results, args.output)
    benchmark.print_summary(results)


if __name__ == "__main__":
    main()
