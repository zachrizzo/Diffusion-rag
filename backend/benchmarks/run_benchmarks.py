"""
Comprehensive benchmark runner that orchestrates all systems and datasets.

This is the main entry point for running the full benchmark suite across:
- NEP/Diffusion RAG
- BM25 Baseline
- Vanilla RAG
- GraphRAG
- Mem0

Supports:
- Parallel execution
- Selective system/dataset filtering
- Progress tracking
- Multiple output formats (JSON, CSV, LaTeX tables, plots)
- Intermediate result caching
- Error recovery
"""

import asyncio
import json
import logging
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import BenchmarkConfig, ExperimentConfig
from .evaluation_framework import (
    BenchmarkOrchestrator,
    BenchmarkResults,
    BenchmarkVisualizer,
    IRMetrics,
    QueryResult,
    ResultManager,
    StatisticalAnalysis,
)
from .nep_wrapper import NEPWrapper
from .baselines.bm25_baseline import BM25Baseline
from .baselines.vanilla_rag_baseline import VanillaRAGBaseline
from .baselines.graphrag_baseline import SimplifiedGraphRAG

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path(__file__).parent / 'benchmark.log')
    ]
)
logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Orchestrates benchmark execution across all systems and datasets."""

    def __init__(
        self,
        config: Optional[BenchmarkConfig] = None,
        output_dir: Optional[Path] = None,
        num_workers: int = 4,
    ):
        """Initialize benchmark runner.

        Args:
            config: BenchmarkConfig instance (uses default if None)
            output_dir: Directory for results (uses config default if None)
            num_workers: Number of parallel workers
        """
        self.config = config or BenchmarkConfig()
        self.output_dir = Path(output_dir) if output_dir else self.config.results_root
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.num_workers = num_workers
        self.result_manager = ResultManager(self.output_dir)

        # Results tracking
        self.all_results: Dict[str, Dict[str, BenchmarkResults]] = {}
        self.intermediate_results_cache = self.output_dir / "intermediate_cache.json"
        self.error_log: List[Dict[str, Any]] = []

        # Initialize system wrappers
        self.systems: Dict[str, Any] = self._initialize_systems()

    def _initialize_systems(self) -> Dict[str, Any]:
        """Initialize all benchmark system wrappers."""
        logger.info("Initializing benchmark systems...")
        systems = {}

        try:
            systems['nep'] = NEPWrapper(self.config)
            logger.info("NEP/Diffusion RAG initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize NEP: {e}")
            self.error_log.append({
                'system': 'nep',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

        try:
            systems['bm25'] = BM25Baseline()
            logger.info("BM25 baseline initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize BM25: {e}")
            self.error_log.append({
                'system': 'bm25',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

        try:
            systems['vanilla_rag'] = VanillaRAGBaseline()
            logger.info("Vanilla RAG initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Vanilla RAG: {e}")
            self.error_log.append({
                'system': 'vanilla_rag',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

        try:
            systems['graphrag'] = SimplifiedGraphRAG()
            logger.info("GraphRAG initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize GraphRAG: {e}")
            self.error_log.append({
                'system': 'graphrag',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

        # Mem0 initialization (optional, API-based)
        try:
            import requests
            health_check = requests.get(
                f"{self.config.systems['mem0_baseline'].base_url}/health",
                timeout=5
            )
            if health_check.status_code == 200:
                systems['mem0'] = 'mem0_api'
                logger.info("Mem0 API available")
        except Exception as e:
            logger.warning(f"Mem0 API not available: {e}")

        logger.info(f"Successfully initialized {len(systems)} systems")
        return systems

    def benchmark_system_dataset(
        self,
        system_name: str,
        dataset_name: str,
        experiment_config: ExperimentConfig,
        skip_cache: bool = False,
    ) -> Optional[BenchmarkResults]:
        """Run benchmark for a single system-dataset combination.

        Args:
            system_name: Name of system to benchmark
            dataset_name: Name of dataset to use
            experiment_config: Experiment configuration
            skip_cache: Skip intermediate caching

        Returns:
            BenchmarkResults or None if failed
        """
        result_key = f"{system_name}_{dataset_name}"
        logger.info(f"Starting benchmark: {result_key}")

        if system_name not in self.systems:
            logger.error(f"System not initialized: {system_name}")
            return None

        try:
            # Load dataset
            dataset_config = self.config.get_dataset_config(dataset_name)
            if not dataset_config.path.exists():
                logger.error(f"Dataset not found: {dataset_config.path}")
                return None

            with open(dataset_config.path) as f:
                dataset = json.load(f)

            # Limit to subset size
            if isinstance(dataset, list):
                dataset = dataset[:experiment_config.num_queries]
            elif isinstance(dataset, dict):
                # Handle dict format with queries/documents split
                if 'queries' in dataset:
                    queries_data = dataset['queries']
                    # Handle dict of queries (MS MARCO format) or list of queries
                    if isinstance(queries_data, dict):
                        # Convert dict to list, limiting by num_queries
                        query_list = []
                        for query_id, query_data in queries_data.items():
                            if len(query_list) >= experiment_config.num_queries:
                                break
                            if isinstance(query_data, dict):
                                query_data['id'] = query_data.get('id', query_data.get('query_id', query_id))
                            query_list.append(query_data)
                        dataset['queries'] = query_list
                    elif isinstance(queries_data, list):
                        dataset['queries'] = queries_data[:experiment_config.num_queries]

            logger.info(f"Loaded {dataset_name} with {len(dataset) if isinstance(dataset, list) else len(dataset.get('queries', []))} items")

            # Run benchmark
            system_wrapper = self.systems[system_name]
            orchestrator = BenchmarkOrchestrator(
                name=f"{system_name}_{dataset_name}",
                dataset_name=dataset_name,
            )
            orchestrator.results.system_name = system_name

            # Prepare data for baseline systems (index passages)
            if system_name in ['bm25', 'vanilla_rag', 'graphrag'] and hasattr(system_wrapper, 'index'):
                # Extract passages from dataset
                passages = {}
                if isinstance(dataset, dict) and 'passages' in dataset:
                    passages_data = dataset['passages']
                    # Handle dict of passages (MS MARCO format)
                    if isinstance(passages_data, dict):
                        passages = {str(k): str(v) for k, v in passages_data.items()}
                    elif isinstance(passages_data, list):
                        passages = {str(i): str(p) for i, p in enumerate(passages_data)}

                if passages:
                    logger.info(f"Indexing {len(passages)} passages for {system_name}...")
                    try:
                        system_wrapper.index(passages)
                        logger.info(f"Successfully indexed passages for {system_name}")
                    except Exception as e:
                        logger.error(f"Failed to index passages for {system_name}: {e}")

            # Process queries
            query_items = dataset if isinstance(dataset, list) else dataset.get('queries', [])

            with tqdm(total=len(query_items), desc=f"{system_name}/{dataset_name}") as pbar:
                for query_item in query_items:
                    try:
                        # Extract query and relevant items
                        if isinstance(query_item, dict):
                            # Support multiple query text field names
                            query_text = query_item.get('query', query_item.get('question', query_item.get('query_text', '')))
                            # Support multiple relevant items field names
                            relevant = query_item.get('relevant_docs', query_item.get('answers', query_item.get('relevant_passage_ids', [])))
                        else:
                            continue

                        # Run retrieval (handle different method names)
                        start_time = time.time()

                        # Try different method names
                        if hasattr(system_wrapper, 'query'):
                            results = system_wrapper.query(
                                query=query_text,
                                dataset_name=dataset_name,
                                k=experiment_config.k_retrieval,
                            )
                        elif hasattr(system_wrapper, 'search'):
                            results = system_wrapper.search(
                                query=query_text,
                                k=experiment_config.k_retrieval,
                            )
                        else:
                            logger.error(f"System {system_name} has no query() or search() method")
                            continue

                        latency_ms = (time.time() - start_time) * 1000

                        # Handle different result formats
                        entropy = None
                        hop_count = 0
                        retrieved = []

                        if system_name == 'nep' and isinstance(results, dict):
                            # NEP returns dict with retrieved_items
                            entropy = results.get('entropy_score', None)
                            hop_count = results.get('hop_count', 0)
                            retrieved = results.get('retrieved_items', [])
                        elif hasattr(results, 'retrieved_ids'):
                            # BM25/VanillaRAG return RetrievalResult with retrieved_ids
                            retrieved = results.retrieved_ids if hasattr(results, 'retrieved_ids') else []
                        elif isinstance(results, dict):
                            retrieved = results.get('items', results.get('retrieved_items', []))
                        elif isinstance(results, list):
                            retrieved = results

                        # Ensure retrieved is a list
                        if not isinstance(retrieved, list):
                            retrieved = []

                        # Create query result
                        k_limit = min(experiment_config.k_retrieval, len(retrieved)) if retrieved else 0
                        query_result = QueryResult(
                            query_id=query_item.get('id', f"q_{pbar.n}"),
                            query_text=query_text,
                            retrieved_items=retrieved[:k_limit],
                            relevant_items=relevant if isinstance(relevant, list) else [relevant],
                            latency_ms=latency_ms,
                            entropy_score=entropy,
                            hop_count=hop_count,
                        )

                        orchestrator.add_query_result(query_result)
                        pbar.update(1)

                    except Exception as e:
                        logger.error(f"Error processing query in {result_key}: {type(e).__name__}: {e}", exc_info=True)
                        self.error_log.append({
                            'system': system_name,
                            'dataset': dataset_name,
                            'error': f"{type(e).__name__}: {str(e)}",
                            'timestamp': datetime.now().isoformat()
                        })
                        pbar.update(1)
                        continue

            # Finalize benchmark
            results = orchestrator.finalize()

            # Save intermediate results
            if not skip_cache:
                self.result_manager.save_results(results, f"{result_key}_interim.json")

            logger.info(f"Completed benchmark: {result_key}")
            return results

        except Exception as e:
            logger.error(f"Failed to complete benchmark {result_key}: {e}")
            self.error_log.append({
                'system': system_name,
                'dataset': dataset_name,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })
            return None

    def run_benchmarks(
        self,
        systems: Optional[List[str]] = None,
        datasets: Optional[List[str]] = None,
        experiment_config: Optional[ExperimentConfig] = None,
        parallel: bool = True,
    ) -> Dict[str, Dict[str, BenchmarkResults]]:
        """Run benchmarks across systems and datasets.

        Args:
            systems: List of systems to benchmark (all if None)
            datasets: List of datasets to use (all if None)
            experiment_config: Experiment configuration
            parallel: Run in parallel

        Returns:
            Dictionary of results keyed by system and dataset
        """
        systems = systems or list(self.systems.keys())
        datasets = datasets or self.config.get_all_dataset_names()
        experiment_config = experiment_config or self.config.default_experiment

        logger.info(f"Starting benchmark suite: {len(systems)} systems x {len(datasets)} datasets")
        logger.info(f"Systems: {systems}")
        logger.info(f"Datasets: {datasets}")

        if parallel and self.num_workers > 1:
            return self._run_benchmarks_parallel(systems, datasets, experiment_config)
        else:
            return self._run_benchmarks_sequential(systems, datasets, experiment_config)

    def _run_benchmarks_sequential(
        self,
        systems: List[str],
        datasets: List[str],
        experiment_config: ExperimentConfig,
    ) -> Dict[str, Dict[str, BenchmarkResults]]:
        """Run benchmarks sequentially."""
        results = {}

        for system in systems:
            results[system] = {}
            for dataset in datasets:
                result = self.benchmark_system_dataset(
                    system, dataset, experiment_config
                )
                if result:
                    results[system][dataset] = result

        return results

    def _run_benchmarks_parallel(
        self,
        systems: List[str],
        datasets: List[str],
        experiment_config: ExperimentConfig,
    ) -> Dict[str, Dict[str, BenchmarkResults]]:
        """Run benchmarks in parallel."""
        results = {s: {} for s in systems}

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {}

            for system in systems:
                for dataset in datasets:
                    future = executor.submit(
                        self.benchmark_system_dataset,
                        system,
                        dataset,
                        experiment_config
                    )
                    futures[future] = (system, dataset)

            # Collect results as they complete
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Benchmark Progress"
            ):
                system, dataset = futures[future]
                try:
                    result = future.result(timeout=600)  # 10 min timeout per benchmark
                    if result:
                        results[system][dataset] = result
                except Exception as e:
                    logger.error(f"Error benchmarking {system}/{dataset}: {e}")
                    self.error_log.append({
                        'system': system,
                        'dataset': dataset,
                        'error': str(e),
                        'timestamp': datetime.now().isoformat()
                    })

        return results

    def generate_comparison_report(
        self,
        results: Dict[str, Dict[str, BenchmarkResults]],
        output_file: Optional[Path] = None,
    ) -> str:
        """Generate comprehensive comparison report.

        Args:
            results: Benchmark results
            output_file: File to save report

        Returns:
            Report text
        """
        report = []
        report.append("=" * 80)
        report.append("COMPREHENSIVE BENCHMARK REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().isoformat()}\n")

        # Executive Summary
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 80)
        report.append(f"Systems Benchmarked: {len(results)}")
        report.append(f"Total Benchmarks: {sum(len(d) for d in results.values())}")

        # System Summary Table
        report.append("\n\nSYSTEM SUMMARY")
        report.append("-" * 80)
        report.append(f"{'System':<15} {'Datasets':<10} {'Avg MRR':<12} {'Avg Latency (ms)':<18}")
        report.append("-" * 80)

        for system_name, datasets_results in results.items():
            if not datasets_results:
                continue

            avg_mrr = np.mean([r.metrics.get('mrr', 0) for r in datasets_results.values()])
            avg_latency = np.mean([
                np.mean([qr.latency_ms for qr in r.query_results])
                for r in datasets_results.values()
            ])

            report.append(
                f"{system_name:<15} {len(datasets_results):<10} {avg_mrr:<12.4f} {avg_latency:<18.2f}"
            )

        # Detailed Results by Dataset
        report.append("\n\nDETAILED RESULTS BY DATASET")
        report.append("=" * 80)

        all_datasets = set()
        for datasets_results in results.values():
            all_datasets.update(datasets_results.keys())

        for dataset_name in sorted(all_datasets):
            report.append(f"\n\nDATASET: {dataset_name}")
            report.append("-" * 80)
            report.append(f"{'Metric':<20} " + " ".join(f"{s:<15}" for s in results.keys()))
            report.append("-" * 80)

            # Collect metrics
            all_metrics = set()
            for system_results in results.values():
                if dataset_name in system_results:
                    all_metrics.update(system_results[dataset_name].metrics.keys())

            for metric in sorted(all_metrics):
                row = f"{metric:<20} "
                for system_name in sorted(results.keys()):
                    if dataset_name in results[system_name]:
                        value = results[system_name][dataset_name].metrics.get(metric, 0)
                        row += f"{value:<15.4f} "
                    else:
                        row += f"{'N/A':<15} "
                report.append(row)

        # Statistical Comparisons
        report.append("\n\nSTATISTICAL COMPARISONS")
        report.append("=" * 80)

        systems_list = list(results.keys())
        if len(systems_list) >= 2:
            report.append("\nPairwise Comparisons (MRR metric):")
            report.append("-" * 80)

            for i, system_a in enumerate(systems_list):
                for system_b in systems_list[i+1:]:
                    scores_a = []
                    scores_b = []

                    for dataset_name in all_datasets:
                        if dataset_name in results[system_a]:
                            scores_a.extend([
                                qr.scores.get('mrr', 0) if qr.scores else 0
                                for qr in results[system_a][dataset_name].query_results
                            ])
                        if dataset_name in results[system_b]:
                            scores_b.extend([
                                qr.scores.get('mrr', 0) if qr.scores else 0
                                for qr in results[system_b][dataset_name].query_results
                            ])

                    if scores_a and scores_b:
                        try:
                            t_test = StatisticalAnalysis.paired_t_test(scores_a, scores_b)
                            report.append(
                                f"\n{system_a} vs {system_b}:"
                            )
                            report.append(f"  p-value: {t_test.get('p_value', 'N/A')}")
                            report.append(f"  Significant: {t_test.get('is_significant', False)}")
                            report.append(f"  Mean difference: {t_test.get('mean_diff', 0):.4f}")
                        except Exception as e:
                            report.append(f"\n{system_a} vs {system_b}: Error in comparison ({e})")

        # Error Log
        if self.error_log:
            report.append(f"\n\nERROR LOG ({len(self.error_log)} errors)")
            report.append("=" * 80)
            for error in self.error_log:
                report.append(f"\n[{error['timestamp']}] {error['system']}")
                if 'dataset' in error:
                    report.append(f"  Dataset: {error['dataset']}")
                report.append(f"  Error: {error['error']}")

        report.append("\n" + "=" * 80)
        report_text = "\n".join(report)

        if output_file:
            output_file.write_text(report_text)
            logger.info(f"Report saved to {output_file}")

        return report_text

    def export_results_csv(
        self,
        results: Dict[str, Dict[str, BenchmarkResults]],
        output_file: Optional[Path] = None,
    ) -> Path:
        """Export results to CSV format.

        Args:
            results: Benchmark results
            output_file: Output file path

        Returns:
            Path to saved CSV
        """
        output_file = output_file or (self.output_dir / "benchmark_results.csv")

        rows = []
        for system_name, datasets_results in results.items():
            for dataset_name, bench_result in datasets_results.items():
                for metric_name, metric_value in bench_result.metrics.items():
                    rows.append({
                        'system': system_name,
                        'dataset': dataset_name,
                        'metric': metric_name,
                        'value': metric_value,
                        'timestamp': bench_result.timestamp.isoformat(),
                    })

        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        logger.info(f"Results exported to CSV: {output_file}")
        return output_file

    def export_results_latex_tables(
        self,
        results: Dict[str, Dict[str, BenchmarkResults]],
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Export results as LaTeX tables for paper.

        Args:
            results: Benchmark results
            output_dir: Output directory

        Returns:
            Path to directory with LaTeX files
        """
        output_dir = output_dir or (self.output_dir / "latex_tables")
        output_dir.mkdir(exist_ok=True, parents=True)

        # Main metrics table
        metrics_data = []
        for system_name in sorted(results.keys()):
            if not results[system_name]:
                continue

            # Average metrics across datasets
            all_mrrs = []
            all_ndcgs = []
            all_recalls = []
            all_latencies = []

            for bench_result in results[system_name].values():
                all_mrrs.append(bench_result.metrics.get('mrr', 0))
                all_ndcgs.append(bench_result.metrics.get('ndcg@10', 0))
                all_recalls.append(bench_result.metrics.get('recall@10', 0))
                all_latencies.extend([qr.latency_ms for qr in bench_result.query_results])

            metrics_data.append({
                'System': system_name.replace('_', '\\_'),
                'MRR': np.mean(all_mrrs),
                'NDCG@10': np.mean(all_ndcgs),
                'Recall@10': np.mean(all_recalls),
                'Latency (ms)': np.mean(all_latencies) if all_latencies else 0,
            })

        df_metrics = pd.DataFrame(metrics_data)
        latex_metrics = df_metrics.to_latex(
            index=False,
            float_format=lambda x: f'{x:.4f}',
            escape=False,
        )

        metrics_file = output_dir / "metrics_comparison.tex"
        metrics_file.write_text(latex_metrics)
        logger.info(f"LaTeX metrics table saved: {metrics_file}")

        # Per-dataset tables
        all_datasets = set()
        for datasets_results in results.values():
            all_datasets.update(datasets_results.keys())

        for dataset_name in sorted(all_datasets):
            dataset_data = []
            for system_name in sorted(results.keys()):
                if dataset_name in results[system_name]:
                    bench_result = results[system_name][dataset_name]
                    dataset_data.append({
                        'System': system_name.replace('_', '\\_'),
                        'MRR': bench_result.metrics.get('mrr', 0),
                        'NDCG@10': bench_result.metrics.get('ndcg@10', 0),
                        'Recall@5': bench_result.metrics.get('recall@5', 0),
                        'F1@10': bench_result.metrics.get('f1@10', 0),
                    })

            if dataset_data:
                df_dataset = pd.DataFrame(dataset_data)
                latex_dataset = df_dataset.to_latex(
                    index=False,
                    float_format=lambda x: f'{x:.4f}',
                    escape=False,
                )

                dataset_file = output_dir / f"results_{dataset_name}.tex"
                dataset_file.write_text(latex_dataset)

        return output_dir

    def generate_plots(
        self,
        results: Dict[str, Dict[str, BenchmarkResults]],
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Generate matplotlib plots for key comparisons.

        Args:
            results: Benchmark results
            output_dir: Output directory

        Returns:
            Path to directory with plots
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn not available, skipping plots")
            return None

        output_dir = output_dir or (self.output_dir / "plots")
        output_dir.mkdir(exist_ok=True, parents=True)

        # 1. Metrics Comparison
        systems = sorted(results.keys())
        metrics_list = ['mrr', 'ndcg@10', 'recall@10', 'f1@10']

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('System Comparison Across Key Metrics', fontsize=16)

        for idx, metric in enumerate(metrics_list):
            ax = axes[idx // 2, idx % 2]

            values = []
            for system_name in systems:
                system_values = [
                    r.metrics.get(metric, 0) for r in results[system_name].values()
                ]
                values.append(np.mean(system_values) if system_values else 0)

            ax.bar(range(len(systems)), values, color='steelblue')
            ax.set_xticks(range(len(systems)))
            ax.set_xticklabels(systems, rotation=45, ha='right')
            ax.set_ylabel('Score')
            ax.set_title(f'{metric.upper()}')
            ax.set_ylim([0, 1])

            # Add value labels
            for i, v in enumerate(values):
                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plot_file = output_dir / "metrics_comparison.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Metrics comparison plot saved: {plot_file}")

        # 2. Latency Comparison
        fig, ax = plt.subplots(figsize=(10, 6))

        latency_data = []
        for system_name in systems:
            for bench_result in results[system_name].values():
                latencies = [qr.latency_ms for qr in bench_result.query_results]
                latency_data.extend([
                    {'System': system_name, 'Latency (ms)': l}
                    for l in latencies
                ])

        df_latency = pd.DataFrame(latency_data)
        if not df_latency.empty and 'System' in df_latency.columns:
            df_latency.boxplot(column='Latency (ms)', by='System', ax=ax)
            ax.set_title('Latency Distribution by System')
            ax.set_xlabel('System')
            plt.suptitle('')  # Remove default title
            plt.tight_layout()

            latency_file = output_dir / "latency_distribution.png"
            plt.savefig(latency_file, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Latency distribution plot saved: {latency_file}")
        else:
            plt.close()
            logger.warning("No latency data available for boxplot")

        # 3. Per-Dataset Performance Heatmap
        all_datasets = set()
        for datasets_results in results.values():
            all_datasets.update(datasets_results.keys())

        heatmap_data = []
        for system in sorted(results.keys()):
            row = {}
            for dataset in sorted(all_datasets):
                if dataset in results[system]:
                    mrr = results[system][dataset].metrics.get('mrr', 0)
                    row[dataset] = mrr
                else:
                    row[dataset] = 0
            heatmap_data.append(row)

        df_heatmap = pd.DataFrame(heatmap_data, index=sorted(results.keys()))

        if not df_heatmap.empty:
            fig, ax = plt.subplots(figsize=(12, 6))
            try:
                sns.heatmap(df_heatmap, annot=True, fmt='.3f', cmap='YlGn', ax=ax, cbar_kws={'label': 'MRR'})
                ax.set_title('MRR Performance Heatmap (System x Dataset)')
                ax.set_xlabel('Dataset')
                ax.set_ylabel('System')
                plt.tight_layout()

                heatmap_file = output_dir / "performance_heatmap.png"
                plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
                plt.close()
                logger.info(f"Performance heatmap saved: {heatmap_file}")
            except Exception as e:
                plt.close()
                logger.warning(f"Could not generate heatmap: {e}")
        else:
            logger.warning("No data available for heatmap")

        return output_dir

    def save_all_results(
        self,
        results: Dict[str, Dict[str, BenchmarkResults]],
    ) -> Dict[str, Path]:
        """Save results in all formats.

        Args:
            results: Benchmark results

        Returns:
            Dictionary with paths to different output formats
        """
        output_paths = {}

        # Save raw JSON
        for system_name, datasets_results in results.items():
            for dataset_name, bench_result in datasets_results.items():
                result_file = self.result_manager.save_results(
                    bench_result,
                    f"{system_name}_{dataset_name}_final.json"
                )
                output_paths[f"{system_name}_{dataset_name}_json"] = result_file

        # Generate and save report
        report_file = self.output_dir / "BENCHMARK_REPORT.txt"
        self.generate_comparison_report(results, report_file)
        output_paths['report'] = report_file

        # Export CSV
        csv_file = self.export_results_csv(results)
        output_paths['csv'] = csv_file

        # Export LaTeX tables
        latex_dir = self.export_results_latex_tables(results)
        output_paths['latex_tables'] = latex_dir

        # Generate plots
        plots_dir = self.generate_plots(results)
        if plots_dir:
            output_paths['plots'] = plots_dir

        # Save error log
        if self.error_log:
            error_file = self.output_dir / "error_log.json"
            with open(error_file, 'w') as f:
                json.dump(self.error_log, f, indent=2)
            output_paths['errors'] = error_file

        # Create manifest (convert Path objects to strings for JSON serialization)
        output_paths_serializable = {k: str(v) for k, v in output_paths.items()}
        manifest = {
            'timestamp': datetime.now().isoformat(),
            'results': output_paths_serializable,
            'summary': {
                'systems': list(results.keys()),
                'datasets': list(set(d for r in results.values() for d in r.keys())),
                'num_errors': len(self.error_log),
            }
        }

        manifest_file = self.output_dir / "manifest.json"
        with open(manifest_file, 'w') as f:
            json.dump(manifest, f, indent=2)
        output_paths['manifest'] = manifest_file

        logger.info(f"All results saved to {self.output_dir}")
        return output_paths


def main():
    """Main entry point for benchmark runner."""
    parser = ArgumentParser(description='Run comprehensive benchmark suite')
    parser.add_argument(
        '--systems',
        nargs='+',
        help='Systems to benchmark (default: all)',
        default=None,
    )
    parser.add_argument(
        '--datasets',
        nargs='+',
        help='Datasets to use (default: all)',
        default=None,
    )
    parser.add_argument(
        '--num-queries',
        type=int,
        default=100,
        help='Number of queries per dataset (default: 100)',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of parallel workers (default: 4)',
    )
    parser.add_argument(
        '--sequential',
        action='store_true',
        help='Run sequentially instead of in parallel',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Output directory for results',
    )

    args = parser.parse_args()

    # Create runner
    runner = BenchmarkRunner(
        output_dir=args.output_dir,
        num_workers=args.workers,
    )

    # Create experiment config
    experiment_config = ExperimentConfig(
        name='full_benchmark_suite',
        num_queries=args.num_queries,
        output_dir=runner.output_dir,
    )

    # Run benchmarks
    print("\n" + "="*80)
    print("STARTING COMPREHENSIVE BENCHMARK SUITE")
    print("="*80)
    print(f"Systems: {args.systems or 'all'}")
    print(f"Datasets: {args.datasets or 'all'}")
    print(f"Workers: {args.workers}")
    print("="*80 + "\n")

    try:
        results = runner.run_benchmarks(
            systems=args.systems,
            datasets=args.datasets,
            experiment_config=experiment_config,
            parallel=not args.sequential,
        )

        # Save results
        output_paths = runner.save_all_results(results)

        # Print summary
        print("\n" + "="*80)
        print("BENCHMARK SUITE COMPLETED")
        print("="*80)
        print(f"\nResults saved to: {runner.output_dir}")
        print("\nOutput files:")
        for key, path in output_paths.items():
            print(f"  {key}: {path}")
        print("\n" + "="*80)

        return 0

    except Exception as e:
        logger.error(f"Benchmark suite failed: {e}", exc_info=True)
        print(f"\nBENCHMARK FAILED: {e}")
        return 1


if __name__ == '__main__':
    exit(main())
