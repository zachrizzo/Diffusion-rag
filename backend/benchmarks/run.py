"""
Unified Benchmark Runner for Diffusion RAG.

All benchmarks use real academic datasets (BeIR, HuggingFace).
No synthetic or quick-test data.

Usage:
    python -m benchmarks.run --preset standard   # Run standard academic suite
    python -m benchmarks.run --preset multihop   # Multi-hop reasoning focus
    python -m benchmarks.run --preset full       # Run EVERYTHING (takes hours)
"""
import argparse
import logging
import subprocess
import sys
import time
from typing import List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger("runner")


def run_command(cmd: List[str], description: str) -> bool:
    """Run a benchmark command and stream output."""
    logger.info(f"\n{'='*80}\nSTARTING: {description}\n{'='*80}")
    start_time = time.time()

    try:
        process = subprocess.run(cmd, check=True)
        duration = time.time() - start_time
        logger.info(f"FINISHED: {description} (took {duration:.1f}s)")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"FAILED: {description} (Exit Code: {e.returncode})")
        return False
    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Diffusion RAG Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Presets (all use real academic datasets):
  standard      SciFact, NFCorpus, HotpotQA
  multihop      HotpotQA, 2WikiMultihop, MuSiQue
  domain        NFCorpus, FiQA, TREC-COVID, SciDocs, ArguAna
  noise         Noise injection on SciFact/NFCorpus
  conversational LoCoMo, ConvoMem
  full          All major benchmarks
"""
    )

    parser.add_argument(
        "--preset",
        choices=["standard", "multihop", "domain", "noise", "conversational", "graphrag_paper", "full"],
        default="standard",
        help="Benchmark preset to run (default: standard)"
    )
    parser.add_argument("--limit", type=int, help="Limit queries per dataset")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")

    args = parser.parse_args()

    # Base command parts
    base_python = [sys.executable, "-m"]
    data_dir_arg = ["--data-dir", args.data_dir]
    limit_arg = ["--limit", str(args.limit)] if args.limit else []

    tasks = []

    # --- Standard (Default) ---
    if args.preset == "standard":
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_diffusion", "--datasets", "scifact", "nfcorpus", "hotpotqa"] + data_dir_arg + limit_arg,
            "desc": "Standard Academic Benchmarks (SciFact, NFCorpus, HotpotQA)"
        })

    # --- GraphRAG Paper ---
    elif args.preset == "graphrag_paper":
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_diffusion", "--datasets", "kevin_scott_podcast"] + data_dir_arg + limit_arg,
            "desc": "GraphRAG Paper Replication (Kevin Scott Podcast)"
        })

    # --- Multi-hop ---
    elif args.preset == "multihop":
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_diffusion", "--datasets", "hotpotqa", "2wikimultihop"] + data_dir_arg + limit_arg,
            "desc": "Multi-hop Reasoning (HotpotQA, 2WikiMultihop)"
        })

    # --- Domain ---
    elif args.preset == "domain":
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_diffusion", "--datasets", "nfcorpus", "fiqa", "trec-covid", "scidocs"] + data_dir_arg + limit_arg,
            "desc": "Domain Generalization (Medical, Finance, Scientific)"
        })

    # --- Noise ---
    elif args.preset == "noise":
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_noise", "--dataset", "scifact", "--noise-types", "distracting", "duplicate", "counterfactual", "irrelevant"] + data_dir_arg + limit_arg,
            "desc": "Noise Robustness (SciFact + all noise types)"
        })

    # --- Conversational ---
    elif args.preset == "conversational":
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_conversational", "--dataset", "locomo"] + data_dir_arg + limit_arg,
            "desc": "Conversational Memory (LoCoMo)"
        })

    # --- Full ---
    elif args.preset == "full":
        # 1. Standard retrieval on major datasets
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_diffusion", "--datasets", "scifact", "nfcorpus", "hotpotqa", "nq"] + data_dir_arg + limit_arg,
            "desc": "Standard Retrieval Benchmarks"
        })
        # 2. Noise robustness
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_noise", "--dataset", "scifact", "--noise-types", "distracting", "duplicate", "counterfactual"] + data_dir_arg + limit_arg,
            "desc": "Noise Robustness Benchmarks"
        })
        # 3. Conversational
        tasks.append({
            "cmd": base_python + ["benchmarks.benchmark_conversational", "--dataset", "locomo"] + data_dir_arg + limit_arg,
            "desc": "Conversational Memory Benchmarks"
        })

    # Execute
    logger.info(f"Running {len(tasks)} benchmark task(s) for preset: {args.preset.upper()}")
    success_count = 0

    for task in tasks:
        if run_command(task["cmd"], task["desc"]):
            success_count += 1

    # Summary
    logger.info(f"\n{'='*80}")
    if success_count == len(tasks):
        logger.info("ALL BENCHMARKS COMPLETED SUCCESSFULLY")
    else:
        logger.warning(f"COMPLETED {success_count}/{len(tasks)} BENCHMARKS")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    main()
