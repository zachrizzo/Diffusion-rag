"""
Noise Robustness Benchmark for Diffusion RAG

Tests how well the retrieval system handles various types of noise:
1. Distracting: Semantically similar but irrelevant passages
2. Duplicate: Near-duplicate passages with minor variations
3. Counterfactual: Passages with incorrect entity substitutions
4. Irrelevant: Completely off-topic passages

Inspired by Magic Mushroom and NoiserBench benchmarks.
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

from diffusion_memory import MemoryItem, MemoryStore, entropy_guided_retrieval

from .benchmark_diffusion import (
    GlobalGraphRAG,
    calculate_mrr,
    calculate_recall,
    set_seeds,
)
from .dataset_loaders import inject_noise, load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# Noise-Specific Metrics
# =============================================================================

def calculate_noise_resistance(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    noise_ids: Set[str],
) -> Dict[str, float]:
    """
    Calculate how well the system resists noise.

    Returns:
        noise_recall: Fraction of noise retrieved (lower is better)
        signal_to_noise: Ratio of relevant to noise in top-k (higher is better)
        noise_position: Average position of first noise item (higher is better)
    """
    relevant_retrieved = sum(1 for rid in retrieved_ids if rid in relevant_ids)
    noise_retrieved = sum(1 for rid in retrieved_ids if rid in noise_ids)

    # Noise recall (lower is better)
    noise_recall = noise_retrieved / len(noise_ids) if noise_ids else 0.0

    # Signal to noise ratio (higher is better)
    snr = relevant_retrieved / (noise_retrieved + 0.1)  # +0.1 to avoid division by zero

    # Position of first noise (higher is better, normalized to 0-1)
    first_noise_pos = len(retrieved_ids)
    for i, rid in enumerate(retrieved_ids):
        if rid in noise_ids:
            first_noise_pos = i
            break
    first_noise_normalized = first_noise_pos / len(retrieved_ids) if retrieved_ids else 1.0

    return {
        "noise_recall": noise_recall,
        "signal_to_noise": snr,
        "first_noise_position": first_noise_normalized,
        "relevant_count": relevant_retrieved,
        "noise_count": noise_retrieved,
    }


def calculate_distractor_confusion(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    distractor_ids: Set[str],
) -> float:
    """
    Measure confusion between relevant and distractor items.

    Distractors are semantically similar but incorrect. Measures if
    the system ranks distractors higher than relevant items.
    """
    relevant_positions = []
    distractor_positions = []

    for i, rid in enumerate(retrieved_ids):
        if rid in relevant_ids:
            relevant_positions.append(i)
        elif rid in distractor_ids:
            distractor_positions.append(i)

    if not relevant_positions or not distractor_positions:
        return 0.0

    # Count inversions: how many distractors appear before relevant items
    inversions = sum(
        1 for r_pos in relevant_positions
        for d_pos in distractor_positions
        if d_pos < r_pos
    )

    # Normalize by total possible inversions
    max_inversions = len(relevant_positions) * len(distractor_positions)
    confusion = inversions / max_inversions if max_inversions > 0 else 0.0

    return confusion


# =============================================================================
# Noise Injection Strategies
# =============================================================================

def inject_distracting_noise(
    passages: Dict[str, str],
    queries: Dict[str, Dict],
    embedder,
    ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[Dict[str, str], Set[str]]:
    """
    Inject semantically similar but irrelevant distractors.

    For each query, create distractors that share vocabulary/topics
    but don't actually answer the query.
    """
    random.seed(seed)
    noise_ids: Set[str] = set()
    passages = dict(passages)

    passage_list = list(passages.values())
    num_noise = int(len(passages) * ratio)

    for i in range(num_noise):
        # Pick two random passages
        p1, p2 = random.sample(passage_list, 2)

        # Create a chimera passage (semantically plausible but factually wrong)
        words1 = p1.split()
        words2 = p2.split()

        # Take entities/nouns from one, context from another
        chimera_words = []
        for j, (w1, w2) in enumerate(zip(words1, words2)):
            if j % 3 == 0:
                chimera_words.append(w2)
            else:
                chimera_words.append(w1)

        noise_id = f"noise_distract_{i}"
        passages[noise_id] = " ".join(chimera_words)
        noise_ids.add(noise_id)

    return passages, noise_ids


def inject_duplicate_noise(
    passages: Dict[str, str],
    ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[Dict[str, str], Set[str]]:
    """
    Inject near-duplicate passages with minor variations.

    Tests whether the system can handle redundancy and still
    prioritize distinct relevant information.
    """
    random.seed(seed)
    noise_ids: Set[str] = set()
    passages = dict(passages)

    passage_items = list(passages.items())
    num_noise = int(len(passages) * ratio)

    variations = [
        lambda w: w.upper() if random.random() > 0.9 else w,
        lambda w: w + "," if random.random() > 0.95 else w,
        lambda w: "" if random.random() > 0.98 else w,  # Drop word
        lambda w: w + " " + w if random.random() > 0.99 else w,  # Duplicate word
    ]

    for i in range(num_noise):
        orig_id, orig_text = random.choice(passage_items)
        words = orig_text.split()

        # Apply random variations
        for j in range(len(words)):
            for var_fn in variations:
                words[j] = var_fn(words[j])

        # Also shuffle sentence order if multiple sentences
        sentences = " ".join(words).split(".")
        if len(sentences) > 2:
            random.shuffle(sentences)
            words = ".".join(sentences).split()

        noise_id = f"noise_duplicate_{i}"
        passages[noise_id] = " ".join(w for w in words if w)
        noise_ids.add(noise_id)

    return passages, noise_ids


def inject_counterfactual_noise(
    passages: Dict[str, str],
    ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[Dict[str, str], Set[str]]:
    """
    Inject passages with incorrect entity substitutions.

    Creates plausible but factually wrong passages by swapping
    entities, dates, or key terms.
    """
    random.seed(seed)
    noise_ids: Set[str] = set()
    passages = dict(passages)

    # Entity substitution pairs
    substitutions = [
        ("2024", "2019"), ("2023", "2020"), ("2025", "2018"),
        ("Python", "Java"), ("JavaScript", "Ruby"), ("Go", "Rust"),
        ("Microsoft", "Apple"), ("Google", "Amazon"), ("Meta", "Twitter"),
        ("increase", "decrease"), ("higher", "lower"), ("better", "worse"),
        ("first", "last"), ("before", "after"), ("above", "below"),
        ("true", "false"), ("positive", "negative"), ("success", "failure"),
        ("million", "thousand"), ("billion", "million"),
    ]

    passage_items = list(passages.items())
    num_noise = int(len(passages) * ratio)

    for i in range(num_noise):
        orig_id, orig_text = random.choice(passage_items)
        text = orig_text

        # Apply 1-3 random substitutions
        for old, new in random.sample(substitutions, min(3, len(substitutions))):
            text = text.replace(old, new).replace(old.lower(), new.lower())

        noise_id = f"noise_counterfactual_{i}"
        passages[noise_id] = text
        noise_ids.add(noise_id)

    return passages, noise_ids


def inject_irrelevant_noise(
    passages: Dict[str, str],
    ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[Dict[str, str], Set[str]]:
    """
    Inject completely irrelevant off-topic passages.

    These should be easy to filter out; tests baseline noise handling.
    """
    random.seed(seed)
    noise_ids: Set[str] = set()
    passages = dict(passages)

    irrelevant_templates = [
        "The weather forecast for tomorrow shows partly cloudy skies with temperatures around {temp} degrees.",
        "Recipe: Combine {ingredient1} with {ingredient2} and bake at 350 degrees for 30 minutes.",
        "Sports update: The {team} won yesterday's game with a score of {score1} to {score2}.",
        "Celebrity news: {celebrity} was spotted at {location} wearing {item}.",
        "Horoscope: {sign} should focus on personal growth this week and avoid conflicts.",
        "Traffic alert: Expect delays on {road} due to construction work.",
        "Movie review: The new film features impressive visuals but a predictable plot.",
        "Fashion tip: This season's trending colors include {color1} and {color2}.",
    ]

    teams = ["Lakers", "Yankees", "Patriots", "Warriors", "Giants"]
    celebrities = ["Someone Famous", "A Star", "The Actor", "Pop Singer"]
    locations = ["downtown", "the beach", "a restaurant", "an airport"]
    colors = ["navy blue", "forest green", "burgundy", "mustard yellow"]

    num_noise = int(len(passages) * ratio)

    for i in range(num_noise):
        template = random.choice(irrelevant_templates)
        text = template.format(
            temp=random.randint(50, 90),
            ingredient1=random.choice(["flour", "sugar", "butter"]),
            ingredient2=random.choice(["eggs", "milk", "chocolate"]),
            team=random.choice(teams),
            score1=random.randint(80, 120),
            score2=random.randint(70, 110),
            celebrity=random.choice(celebrities),
            location=random.choice(locations),
            item=random.choice(["sunglasses", "a hat", "designer shoes"]),
            sign=random.choice(["Aries", "Taurus", "Gemini", "Cancer"]),
            road=random.choice(["Highway 101", "Main Street", "the interstate"]),
            color1=random.choice(colors),
            color2=random.choice(colors),
        )

        noise_id = f"noise_irrelevant_{i}"
        passages[noise_id] = text
        noise_ids.add(noise_id)

    return passages, noise_ids


# =============================================================================
# Benchmark Runner
# =============================================================================

def run_noise_benchmark(
    base_dataset: str,
    data_dir: Path,
    noise_types: List[str],
    noise_ratio: float = 0.3,
    limit_queries: int = 50,
    max_docs: int = 5000,
    top_k: int = 8,
    seed: int = 42,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Run noise robustness benchmark.

    Tests each method against different noise types and compares
    degradation from clean baseline.
    """
    set_seeds(seed)

    # Load base dataset
    logger.info(f"Loading base dataset: {base_dataset}")
    passages, queries = load_dataset(base_dataset, data_dir, max_docs=max_docs, max_queries=limit_queries)

    if not passages:
        logger.error("Failed to load dataset")
        return {}

    # Truncate
    passages = dict(list(passages.items())[:max_docs])
    queries = dict(list(queries.items())[:limit_queries])

    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    # First run clean baseline
    logger.info("Running clean baseline...")
    clean_metrics = _run_single_benchmark(
        passages=passages,
        queries=queries,
        noise_ids=set(),
        data_dir=data_dir,
        name="clean",
        top_k=top_k,
    )
    results["clean"] = clean_metrics

    # Run for each noise type
    for noise_type in noise_types:
        logger.info(f"\nRunning with {noise_type} noise (ratio={noise_ratio})...")

        # Inject noise
        if noise_type == "distracting":
            noisy_passages, noise_ids = inject_distracting_noise(passages, queries, None, noise_ratio, seed)
        elif noise_type == "duplicate":
            noisy_passages, noise_ids = inject_duplicate_noise(passages, noise_ratio, seed)
        elif noise_type == "counterfactual":
            noisy_passages, noise_ids = inject_counterfactual_noise(passages, noise_ratio, seed)
        elif noise_type == "irrelevant":
            noisy_passages, noise_ids = inject_irrelevant_noise(passages, noise_ratio, seed)
        else:
            logger.warning(f"Unknown noise type: {noise_type}")
            continue

        logger.info(f"Injected {len(noise_ids)} {noise_type} noise passages")

        metrics = _run_single_benchmark(
            passages=noisy_passages,
            queries=queries,
            noise_ids=noise_ids,
            data_dir=data_dir,
            name=noise_type,
            top_k=top_k,
        )
        results[noise_type] = metrics

    return results


def _run_single_benchmark(
    passages: Dict[str, str],
    queries: Dict[str, Dict],
    noise_ids: Set[str],
    data_dir: Path,
    name: str,
    top_k: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Run benchmark with given passages and return metrics per method."""
    store_path = data_dir / f"benchmark_noise_{name}.db"
    store = MemoryStore(db_path=store_path)
    store.reset()

    USER_ID = f"noise_bench_{name}"

    # Ingest
    for pid, text in passages.items():
        mem = MemoryItem(
            id=pid,
            user_id=USER_ID,
            timestamp=datetime.now(timezone.utc),
            last_accessed=datetime.now(timezone.utc),
            content=text
        )
        store.upsert(mem)

    # Build graph baseline
    global_graph = GlobalGraphRAG(store, k=16)
    global_graph.build_graph(USER_ID)

    # Results
    method_results: Dict[str, Dict[str, List[float]]] = {
        "baseline": {"recall": [], "mrr": [], "noise_recall": [], "snr": []},
        "global_graph": {"recall": [], "mrr": [], "noise_recall": [], "snr": []},
        "diffusion": {"recall": [], "mrr": [], "noise_recall": [], "snr": []},
    }

    for qid, q_data in queries.items():
        query_text = q_data["query_text"]
        relevant_ids = set(map(str, q_data["relevant_passage_ids"]))

        # Baseline
        q_vec = store.embedder.embed(query_text)
        baseline_hits = store.search(user_id=USER_ID, query_vector=q_vec, top_k=top_k)
        baseline_ids = [item[0].id for item in baseline_hits]

        method_results["baseline"]["recall"].append(calculate_recall(baseline_ids, relevant_ids, top_k))
        method_results["baseline"]["mrr"].append(calculate_mrr(baseline_ids, relevant_ids))
        noise_metrics = calculate_noise_resistance(baseline_ids, relevant_ids, noise_ids)
        method_results["baseline"]["noise_recall"].append(noise_metrics["noise_recall"])
        method_results["baseline"]["snr"].append(noise_metrics["signal_to_noise"])

        # Global Graph
        graph_hits = global_graph.search(query_text, top_k=top_k)
        graph_ids = [item[0].id for item in graph_hits]

        method_results["global_graph"]["recall"].append(calculate_recall(graph_ids, relevant_ids, top_k))
        method_results["global_graph"]["mrr"].append(calculate_mrr(graph_ids, relevant_ids))
        noise_metrics = calculate_noise_resistance(graph_ids, relevant_ids, noise_ids)
        method_results["global_graph"]["noise_recall"].append(noise_metrics["noise_recall"])
        method_results["global_graph"]["snr"].append(noise_metrics["signal_to_noise"])

        # Diffusion
        diff_hits = entropy_guided_retrieval(store=store, user_id=USER_ID, query=query_text, top_m=top_k)
        diff_ids = [hit.item.id for hit in diff_hits]

        method_results["diffusion"]["recall"].append(calculate_recall(diff_ids, relevant_ids, top_k))
        method_results["diffusion"]["mrr"].append(calculate_mrr(diff_ids, relevant_ids))
        noise_metrics = calculate_noise_resistance(diff_ids, relevant_ids, noise_ids)
        method_results["diffusion"]["noise_recall"].append(noise_metrics["noise_recall"])
        method_results["diffusion"]["snr"].append(noise_metrics["signal_to_noise"])

    # Aggregate
    final_metrics: Dict[str, Dict[str, float]] = {}
    for method, metrics in method_results.items():
        final_metrics[method] = {
            metric: float(np.mean(values)) if values else 0.0
            for metric, values in metrics.items()
        }

    return final_metrics


def print_noise_results(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    """Print noise benchmark results."""
    print("\n" + "=" * 90)
    print("NOISE ROBUSTNESS BENCHMARK RESULTS")
    print("=" * 90)

    for noise_type, method_metrics in results.items():
        print(f"\n--- {noise_type.upper()} ---")
        print(f"{'Method':<15} | {'Recall@8':<10} | {'MRR':<10} | {'Noise Recall':<12} | {'SNR':<10}")
        print("-" * 70)

        for method in ["baseline", "global_graph", "diffusion"]:
            if method not in method_metrics:
                continue
            m = method_metrics[method]
            recall = m.get("recall", 0) * 100
            mrr = m.get("mrr", 0)
            noise_recall = m.get("noise_recall", 0) * 100
            snr = m.get("snr", 0)

            print(f"{method:<15} | {recall:>8.2f}% | {mrr:>8.4f} | {noise_recall:>10.2f}% | {snr:>8.2f}")

    # Degradation analysis
    if "clean" in results:
        print("\n" + "=" * 90)
        print("DEGRADATION FROM CLEAN BASELINE")
        print("=" * 90)

        clean = results["clean"]
        for noise_type, method_metrics in results.items():
            if noise_type == "clean":
                continue

            print(f"\n{noise_type}:")
            for method in ["baseline", "global_graph", "diffusion"]:
                clean_recall = clean[method].get("recall", 0)
                noisy_recall = method_metrics[method].get("recall", 0)
                degradation = (clean_recall - noisy_recall) / clean_recall * 100 if clean_recall > 0 else 0

                print(f"  {method:<15}: {degradation:>6.2f}% recall degradation")


# =============================================================================
# CLI
# =============================================================================

def main():
    """Main CLI for noise benchmark."""
    parser = argparse.ArgumentParser(description="Run Noise Robustness Benchmark")

    parser.add_argument("--dataset", default="scifact", help="Base dataset")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent.parent / "data")
    parser.add_argument("--noise-types", nargs="+",
                        default=["distracting", "duplicate", "counterfactual", "irrelevant"],
                        choices=["distracting", "duplicate", "counterfactual", "irrelevant"],
                        help="Types of noise to test")
    parser.add_argument("--noise-ratio", type=float, default=0.3, help="Noise ratio (0.0-1.0)")
    parser.add_argument("--limit", type=int, default=50, help="Number of queries")
    parser.add_argument("--max-docs", type=int, default=5000, help="Max documents")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-format", choices=["table", "json"], default="table")

    args = parser.parse_args()

    results = run_noise_benchmark(
        base_dataset=args.dataset,
        data_dir=args.data_dir,
        noise_types=args.noise_types,
        noise_ratio=args.noise_ratio,
        limit_queries=args.limit,
        max_docs=args.max_docs,
        seed=args.seed,
    )

    if args.output_format == "table":
        print_noise_results(results)
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
