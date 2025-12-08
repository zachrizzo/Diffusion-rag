"""
Conversational Memory Benchmark for Diffusion RAG

Tests the system's ability to leverage user context for personalized retrieval.
Evaluates on datasets designed for long-term conversational memory:
- LoCoMo: Long-term conversational memory (300 turns, 9K tokens)
- ConvoMem: 75K QA pairs across memory tasks

This benchmark specifically tests the `user_context` feature of entropy_guided_retrieval.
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
    calculate_mrr,
    calculate_ndcg,
    calculate_recall,
    set_seeds,
)
from .dataset_loaders import load_dataset
from .report import BenchmarkResults, generate_table_report, save_report

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# Conversational Memory Specific Metrics
# =============================================================================

def calculate_context_improvement(
    with_context_scores: List[float],
    without_context_scores: List[float]
) -> Dict[str, float]:
    """
    Calculate improvement from using context.

    Returns:
        Dict with mean improvement, % improved, and statistical significance
    """
    if len(with_context_scores) != len(without_context_scores):
        return {"improvement": 0.0, "pct_improved": 0.0}

    improvements = []
    improved_count = 0

    for with_ctx, without_ctx in zip(with_context_scores, without_context_scores):
        diff = with_ctx - without_ctx
        improvements.append(diff)
        if diff > 0.01:  # 1% margin
            improved_count += 1

    return {
        "mean_improvement": float(np.mean(improvements)),
        "median_improvement": float(np.median(improvements)),
        "pct_improved": improved_count / len(improvements) if improvements else 0.0,
        "std": float(np.std(improvements)),
    }


def calculate_temporal_accuracy(
    retrieved_timestamps: List[datetime],
    query_timestamp: datetime,
    expected_recency: str = "recent"  # "recent", "old", "mixed"
) -> float:
    """
    Measure if retrieval respects temporal expectations.

    For queries about recent events, recent memories should rank higher.
    """
    if not retrieved_timestamps:
        return 0.0

    # Calculate age of each result relative to query
    ages = [(query_timestamp - ts).total_seconds() / 3600 for ts in retrieved_timestamps]  # hours

    if expected_recency == "recent":
        # For recent queries, younger results should come first
        # Score based on how well sorted by age (ascending)
        sorted_ages = sorted(ages)
        if ages == sorted_ages:
            return 1.0
        # Kendall tau correlation
        concordant = sum(1 for i in range(len(ages)) for j in range(i+1, len(ages)) if ages[i] < ages[j])
        total = len(ages) * (len(ages) - 1) / 2
        return concordant / total if total > 0 else 0.0

    elif expected_recency == "old":
        # For historical queries, older results should come first
        sorted_ages = sorted(ages, reverse=True)
        if ages == sorted_ages:
            return 1.0
        concordant = sum(1 for i in range(len(ages)) for j in range(i+1, len(ages)) if ages[i] > ages[j])
        total = len(ages) * (len(ages) - 1) / 2
        return concordant / total if total > 0 else 0.0

    return 0.5  # mixed expectation


# =============================================================================
# Synthetic Conversational Dataset Generator
# =============================================================================

def generate_synthetic_conversation_data(
    num_users: int = 10,
    turns_per_user: int = 50,
    queries_per_user: int = 10,
) -> Tuple[Dict[str, str], Dict[str, Dict]]:
    """
    Generate synthetic conversational data for testing.

    Creates realistic user memory patterns with:
    - Personal facts (name, job, preferences)
    - Project/work information
    - Temporal events (meetings, deadlines)
    - Emotional states and activities
    """
    passages: Dict[str, str] = {}
    queries: Dict[str, Dict] = {}

    # Templates for different memory types
    memory_templates = {
        "personal": [
            "My name is {name} and I work as a {job}.",
            "I prefer {preference1} over {preference2}.",
            "I live in {city} and have been here for {years} years.",
            "My favorite programming language is {language}.",
        ],
        "project": [
            "I'm working on the {project} project, which involves {task}.",
            "The {project} deadline is {date}.",
            "We had a meeting about {project} and decided to {decision}.",
            "The {project} team includes {team_members}.",
        ],
        "temporal": [
            "Yesterday I {activity} and it took {duration}.",
            "Last week I finished {task} for {project}.",
            "Tomorrow I have a meeting about {topic}.",
            "On {date} I need to submit {deliverable}.",
        ],
        "emotional": [
            "I'm feeling {emotion} today because {reason}.",
            "I stayed up until {time} working on {task}.",
            "I'm excited about {event} coming up.",
            "I'm stressed about {stressor}.",
        ],
    }

    # Fill-in values
    names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry", "Ivy", "Jack"]
    jobs = ["software engineer", "data scientist", "product manager", "designer", "researcher"]
    projects = ["Apollo", "Phoenix", "Titan", "Neptune", "Atlas"]
    languages = ["Python", "TypeScript", "Rust", "Go", "Java"]
    cities = ["San Francisco", "New York", "Seattle", "Austin", "Boston"]
    emotions = ["productive", "tired", "motivated", "frustrated", "happy"]

    for user_idx in range(num_users):
        user_id = f"user_{user_idx}"
        user_name = names[user_idx % len(names)]
        user_job = jobs[user_idx % len(jobs)]
        user_project = projects[user_idx % len(projects)]
        user_city = cities[user_idx % len(cities)]

        user_memories: List[Tuple[str, str, datetime]] = []  # (id, text, timestamp)

        # Generate memories over time
        base_time = datetime.now(timezone.utc)

        for turn_idx in range(turns_per_user):
            # Random category
            category = random.choice(list(memory_templates.keys()))
            template = random.choice(memory_templates[category])

            # Fill template
            text = template.format(
                name=user_name,
                job=user_job,
                project=user_project,
                city=user_city,
                language=random.choice(languages),
                preference1=random.choice(["coffee", "tea", "morning work", "evening work"]),
                preference2=random.choice(["tea", "coffee", "evening work", "morning work"]),
                years=random.randint(1, 10),
                task=random.choice(["refactoring", "testing", "documentation", "optimization"]),
                date=f"next {random.choice(['Monday', 'Tuesday', 'Wednesday'])}",
                decision=random.choice(["use microservices", "add more tests", "simplify the API"]),
                team_members=f"{random.choice(names)} and {random.choice(names)}",
                activity=random.choice(["debugged a race condition", "wrote tests", "reviewed PRs"]),
                duration=f"{random.randint(1, 4)} hours",
                topic=random.choice(["roadmap", "architecture", "retrospective"]),
                deliverable=random.choice(["the proposal", "the report", "the prototype"]),
                emotion=random.choice(emotions),
                reason=random.choice(["the project is going well", "lots of meetings", "a bug was fixed"]),
                time=f"{random.randint(1, 4)} AM",
                event=random.choice(["the launch", "the demo", "the conference"]),
                stressor=random.choice(["the deadline", "the complexity", "the uncertainty"]),
            )

            # Timestamp (older memories have older timestamps)
            hours_ago = (turns_per_user - turn_idx) * 2  # 2 hours between memories
            timestamp = base_time.replace(hour=base_time.hour - hours_ago % 24)

            mem_id = f"{user_id}_mem_{turn_idx}"
            passages[mem_id] = text
            user_memories.append((mem_id, text, timestamp))

        # Generate queries for this user
        for q_idx in range(queries_per_user):
            # Pick a random memory to query about
            relevant_mem = random.choice(user_memories)
            relevant_id, relevant_text, _ = relevant_mem

            # Create a query that should retrieve this memory
            if "project" in relevant_text.lower():
                query = f"What am I working on for {user_project}?"
                context = f"{user_name} is a {user_job} working on {user_project}"
            elif "deadline" in relevant_text.lower():
                query = "When is my next deadline?"
                context = f"{user_name} has deadlines for {user_project}"
            elif "feeling" in relevant_text.lower() or "tired" in relevant_text.lower():
                query = "How have I been feeling lately?"
                context = f"{user_name} has been working hard on {user_project}"
            elif "meeting" in relevant_text.lower():
                query = "What meetings do I have?"
                context = f"{user_name} works with a team on {user_project}"
            else:
                query = f"What do I know about {user_name}'s work?"
                context = f"{user_name} is a {user_job} in {user_city}"

            qid = f"{user_id}_q_{q_idx}"
            queries[qid] = {
                "query_text": query,
                "relevant_passage_ids": [relevant_id],
                "user_id": user_id,
                "user_context": context,
            }

    return passages, queries


# =============================================================================
# Benchmark Runner
# =============================================================================

def run_conversational_benchmark(
    passages: Dict[str, str],
    queries: Dict[str, Dict],
    store_path: Path,
    limit_queries: int = 50,
    top_k: int = 8,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, List[float]]]]:
    """
    Run conversational memory benchmark.

    Compares retrieval with and without user context.
    """
    store = MemoryStore(db_path=store_path)
    store.reset()

    logger.info(f"Ingesting {len(passages)} conversational memories...")
    start_ingest = time.time()

    # Group passages by user
    user_passages: Dict[str, List[Tuple[str, str]]] = {}
    for pid, text in passages.items():
        # Extract user_id from passage id (format: user_X_mem_Y)
        parts = pid.split("_")
        if len(parts) >= 2:
            user_id = "_".join(parts[:2])
        else:
            user_id = "default_user"

        if user_id not in user_passages:
            user_passages[user_id] = []
        user_passages[user_id].append((pid, text))

    # Ingest per user
    for user_id, user_mems in user_passages.items():
        for pid, text in user_mems:
            mem = MemoryItem(
                id=pid,
                user_id=user_id,
                timestamp=datetime.now(timezone.utc),
                last_accessed=datetime.now(timezone.utc),
                content=text
            )
            store.upsert(mem)

    logger.info(f"Ingestion took {time.time() - start_ingest:.2f}s")

    # Initialize results
    results: Dict[str, Dict[str, List[float]]] = {
        "without_context": {"recall": [], "mrr": [], "ndcg": [], "latency": []},
        "with_context": {"recall": [], "mrr": [], "ndcg": [], "latency": []},
    }

    # Run queries
    query_items = list(queries.items())[:limit_queries]
    logger.info(f"Running {len(query_items)} conversational queries...")

    for i, (qid, q_data) in enumerate(query_items):
        query_text = q_data["query_text"]
        relevant_ids = set(map(str, q_data["relevant_passage_ids"]))
        user_id = q_data.get("user_id", "default_user")
        user_context = q_data.get("user_context", "")

        # Without context
        t0 = time.time()
        hits_no_ctx = entropy_guided_retrieval(
            store=store,
            user_id=user_id,
            query=query_text,
            top_m=top_k,
            user_context=None,
        )
        t_no_ctx = time.time() - t0

        ids_no_ctx = [hit.item.id for hit in hits_no_ctx]
        results["without_context"]["latency"].append(t_no_ctx)
        results["without_context"]["recall"].append(calculate_recall(ids_no_ctx, relevant_ids, top_k))
        results["without_context"]["mrr"].append(calculate_mrr(ids_no_ctx, relevant_ids))
        results["without_context"]["ndcg"].append(calculate_ndcg(ids_no_ctx, relevant_ids, top_k))

        # With context
        t0 = time.time()
        hits_with_ctx = entropy_guided_retrieval(
            store=store,
            user_id=user_id,
            query=query_text,
            top_m=top_k,
            user_context=user_context,
        )
        t_with_ctx = time.time() - t0

        ids_with_ctx = [hit.item.id for hit in hits_with_ctx]
        results["with_context"]["latency"].append(t_with_ctx)
        results["with_context"]["recall"].append(calculate_recall(ids_with_ctx, relevant_ids, top_k))
        results["with_context"]["mrr"].append(calculate_mrr(ids_with_ctx, relevant_ids))
        results["with_context"]["ndcg"].append(calculate_ndcg(ids_with_ctx, relevant_ids, top_k))

        if (i + 1) % 20 == 0:
            logger.info(f"Processed {i + 1}/{len(query_items)} queries")

    # Calculate final metrics
    final_metrics: Dict[str, Dict[str, float]] = {}
    for method in results:
        final_metrics[method] = {
            metric: float(np.mean(values)) if values else 0.0
            for metric, values in results[method].items()
        }

    # Calculate improvement metrics
    improvement = calculate_context_improvement(
        results["with_context"]["recall"],
        results["without_context"]["recall"]
    )
    final_metrics["improvement"] = improvement

    return final_metrics, results


def print_conversational_results(metrics: Dict[str, Dict[str, float]]) -> None:
    """Print conversational benchmark results."""
    print("\n" + "=" * 70)
    print("CONVERSATIONAL MEMORY BENCHMARK RESULTS")
    print("=" * 70)

    print(f"\n{'Method':<20} | {'Recall@8':<10} | {'MRR':<10} | {'NDCG':<10} | {'Latency(ms)':<12}")
    print("-" * 70)

    for method in ["without_context", "with_context"]:
        if method not in metrics:
            continue
        r = metrics[method]
        recall = r.get('recall', 0) * 100
        mrr = r.get('mrr', 0)
        ndcg = r.get('ndcg', 0)
        latency = r.get('latency', 0) * 1000

        print(f"{method:<20} | {recall:>8.2f}% | {mrr:>8.4f} | {ndcg:>8.4f} | {latency:>10.1f}")

    if "improvement" in metrics:
        imp = metrics["improvement"]
        print("\n" + "-" * 70)
        print("CONTEXT IMPROVEMENT ANALYSIS:")
        print(f"  Mean Recall Improvement: {imp.get('mean_improvement', 0)*100:.2f}%")
        print(f"  Queries Improved: {imp.get('pct_improved', 0)*100:.1f}%")


# =============================================================================
# CLI
# =============================================================================

def main():
    """Main CLI for conversational benchmark."""
    parser = argparse.ArgumentParser(description="Run Conversational Memory Benchmark")

    parser.add_argument("--dataset", choices=["locomo", "convomem"],
                        default="locomo", help="Dataset to use (real academic datasets only)")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent.parent / "data")
    parser.add_argument("--limit", type=int, default=50, help="Number of queries")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-format", choices=["table", "json"], default="table")

    args = parser.parse_args()
    set_seeds(args.seed)

    # Load real dataset
    logger.info(f"Loading {args.dataset} dataset...")
    passages, queries = load_dataset(args.dataset, args.data_dir)

    if not passages:
        logger.error("No data loaded")
        return

    # Run benchmark
    db_path = args.data_dir / f"benchmark_conversational_{args.dataset}.db"
    metrics, raw_results = run_conversational_benchmark(
        passages=passages,
        queries=queries,
        store_path=db_path,
        limit_queries=args.limit,
    )

    # Print results
    print_conversational_results(metrics)

    if args.output_format == "json":
        print("\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
