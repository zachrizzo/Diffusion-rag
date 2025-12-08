"""
Results aggregation and reporting for Diffusion RAG benchmarks.

Generates:
- Per-dataset breakdown tables
- Cross-dataset aggregation
- Statistical significance testing
- Multiple output formats (table, JSON, CSV, LaTeX)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


# =============================================================================
# Statistical Analysis
# =============================================================================

def paired_ttest(method1_scores: List[float], method2_scores: List[float]) -> Dict[str, float]:
    """
    Perform paired t-test between two methods.

    Returns:
        Dict with t-statistic, p-value, and whether difference is significant
    """
    if len(method1_scores) != len(method2_scores) or len(method1_scores) < 3:
        return {"t_stat": 0.0, "p_value": 1.0, "significant": False}

    t_stat, p_value = stats.ttest_rel(method1_scores, method2_scores)

    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "significant": p_value < 0.05
    }


def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Apply Bonferroni correction for multiple comparisons.

    Args:
        p_values: List of p-values
        alpha: Significance level

    Returns:
        List of booleans indicating significance after correction
    """
    if not p_values:
        return []

    corrected_alpha = alpha / len(p_values)
    return [p < corrected_alpha for p in p_values]


def compute_confidence_interval(
    values: List[float],
    confidence: float = 0.95
) -> Dict[str, float]:
    """Compute confidence interval for a list of values."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0}

    values = np.array(values)
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    n = len(values)

    if n < 2:
        return {"mean": float(mean), "ci_low": float(mean), "ci_high": float(mean), "std": 0.0}

    # t-value for confidence interval
    t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
    margin = t_val * std / np.sqrt(n)

    return {
        "mean": float(mean),
        "ci_low": float(mean - margin),
        "ci_high": float(mean + margin),
        "std": float(std)
    }


# =============================================================================
# Results Aggregation
# =============================================================================

class BenchmarkResults:
    """Container for benchmark results across datasets and methods."""

    def __init__(self):
        self.results: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
        self.metadata: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "datasets": [],
            "methods": ["baseline", "global_graph", "diffusion"],
            "metrics": ["recall", "mrr", "ndcg", "latency", "diversity"]
        }

    def add_dataset_results(
        self,
        dataset_name: str,
        method: str,
        recall_scores: List[float],
        mrr_scores: List[float],
        latencies: List[float],
        ndcg_scores: Optional[List[float]] = None,
        diversity_scores: Optional[List[float]] = None,
    ) -> None:
        """Add results for a method on a dataset."""
        if dataset_name not in self.results:
            self.results[dataset_name] = {}
            self.metadata["datasets"].append(dataset_name)

        self.results[dataset_name][method] = {
            "recall": recall_scores,
            "mrr": mrr_scores,
            "latency": latencies,
            "ndcg": ndcg_scores or [],
            "diversity": diversity_scores or [],
        }

    def get_summary(self, dataset_name: str) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Get summary statistics for a dataset."""
        if dataset_name not in self.results:
            return {}

        summary = {}
        for method, metrics in self.results[dataset_name].items():
            summary[method] = {}
            for metric_name, values in metrics.items():
                if values:
                    ci = compute_confidence_interval(values)
                    summary[method][metric_name] = {
                        "mean": ci["mean"],
                        "std": ci["std"],
                        "ci_low": ci["ci_low"],
                        "ci_high": ci["ci_high"],
                        "n": len(values)
                    }
        return summary

    def get_aggregate_summary(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Get aggregate summary across all datasets."""
        aggregate: Dict[str, Dict[str, List[float]]] = {}

        for dataset_name, methods in self.results.items():
            for method, metrics in methods.items():
                if method not in aggregate:
                    aggregate[method] = {m: [] for m in ["recall", "mrr", "ndcg", "latency", "diversity"]}

                for metric_name, values in metrics.items():
                    if values:
                        # Use mean per dataset for aggregation
                        aggregate[method][metric_name].append(np.mean(values))

        summary = {}
        for method, metrics in aggregate.items():
            summary[method] = {}
            for metric_name, values in metrics.items():
                if values:
                    ci = compute_confidence_interval(values)
                    summary[method][metric_name] = ci

        return summary

    def compute_significance(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Compute statistical significance between diffusion and baselines."""
        significance = {}

        for dataset_name, methods in self.results.items():
            significance[dataset_name] = {}

            if "diffusion" not in methods:
                continue

            diffusion_metrics = methods["diffusion"]

            for baseline in ["baseline", "global_graph"]:
                if baseline not in methods:
                    continue

                baseline_metrics = methods[baseline]
                significance[dataset_name][f"diffusion_vs_{baseline}"] = {}

                for metric in ["recall", "mrr", "ndcg"]:
                    if metric in diffusion_metrics and metric in baseline_metrics:
                        diff_scores = diffusion_metrics[metric]
                        base_scores = baseline_metrics[metric]

                        if diff_scores and base_scores:
                            result = paired_ttest(diff_scores, base_scores)
                            significance[dataset_name][f"diffusion_vs_{baseline}"][metric] = result

        return significance

    def count_wins(self) -> Dict[str, Dict[str, int]]:
        """Count wins/losses/ties for diffusion vs baselines across datasets."""
        wins = {
            "vs_baseline": {"wins": 0, "losses": 0, "ties": 0},
            "vs_global_graph": {"wins": 0, "losses": 0, "ties": 0},
        }

        for dataset_name, methods in self.results.items():
            if "diffusion" not in methods:
                continue

            diff_recall = np.mean(methods["diffusion"].get("recall", [0]))

            for baseline_key, label in [("baseline", "vs_baseline"), ("global_graph", "vs_global_graph")]:
                if baseline_key in methods:
                    base_recall = np.mean(methods[baseline_key].get("recall", [0]))
                    if diff_recall > base_recall + 0.01:  # 1% margin
                        wins[label]["wins"] += 1
                    elif diff_recall < base_recall - 0.01:
                        wins[label]["losses"] += 1
                    else:
                        wins[label]["ties"] += 1

        return wins


# =============================================================================
# Report Generation
# =============================================================================

def generate_table_report(results: BenchmarkResults) -> str:
    """Generate a text table report."""
    lines = []
    lines.append("=" * 80)
    lines.append("DIFFUSION RAG BENCHMARK RESULTS")
    lines.append(f"Generated: {results.metadata['timestamp']}")
    lines.append("=" * 80)

    # Per-dataset results
    for dataset_name in results.metadata["datasets"]:
        lines.append(f"\n{'='*60}")
        lines.append(f"Dataset: {dataset_name}")
        lines.append("=" * 60)

        summary = results.get_summary(dataset_name)
        if not summary:
            lines.append("No results available")
            continue

        # Header
        lines.append(f"{'Method':<15} | {'Recall@8':<12} | {'MRR':<12} | {'NDCG':<12} | {'Latency(ms)':<12}")
        lines.append("-" * 75)

        for method in ["baseline", "global_graph", "diffusion"]:
            if method not in summary:
                continue

            m = summary[method]
            recall = m.get("recall", {}).get("mean", 0) * 100
            mrr = m.get("mrr", {}).get("mean", 0)
            ndcg = m.get("ndcg", {}).get("mean", 0)
            latency = m.get("latency", {}).get("mean", 0) * 1000

            lines.append(f"{method.capitalize():<15} | {recall:>10.2f}% | {mrr:>10.4f} | {ndcg:>10.4f} | {latency:>10.1f}")

    # Aggregate summary
    lines.append(f"\n{'='*60}")
    lines.append("AGGREGATE SUMMARY (across all datasets)")
    lines.append("=" * 60)

    agg_summary = results.get_aggregate_summary()
    lines.append(f"{'Method':<15} | {'Recall@8':<12} | {'MRR':<12} | {'NDCG':<12} | {'Latency(ms)':<12}")
    lines.append("-" * 75)

    for method in ["baseline", "global_graph", "diffusion"]:
        if method not in agg_summary:
            continue

        m = agg_summary[method]
        recall = m.get("recall", {}).get("mean", 0) * 100
        mrr = m.get("mrr", {}).get("mean", 0)
        ndcg = m.get("ndcg", {}).get("mean", 0)
        latency = m.get("latency", {}).get("mean", 0) * 1000

        lines.append(f"{method.capitalize():<15} | {recall:>10.2f}% | {mrr:>10.4f} | {ndcg:>10.4f} | {latency:>10.1f}")

    # Win/loss summary
    wins = results.count_wins()
    lines.append(f"\n{'='*60}")
    lines.append("WIN/LOSS SUMMARY (Diffusion vs Baselines)")
    lines.append("=" * 60)
    for comparison, counts in wins.items():
        lines.append(f"{comparison}: W={counts['wins']} L={counts['losses']} T={counts['ties']}")

    return "\n".join(lines)


def generate_json_report(results: BenchmarkResults) -> str:
    """Generate a JSON report."""
    report = {
        "metadata": results.metadata,
        "per_dataset": {},
        "aggregate": results.get_aggregate_summary(),
        "significance": results.compute_significance(),
        "win_loss": results.count_wins(),
    }

    for dataset_name in results.metadata["datasets"]:
        report["per_dataset"][dataset_name] = results.get_summary(dataset_name)

    return json.dumps(report, indent=2)


def generate_csv_report(results: BenchmarkResults) -> str:
    """Generate a CSV report."""
    lines = ["dataset,method,recall,mrr,ndcg,latency_ms,n_queries"]

    for dataset_name in results.metadata["datasets"]:
        summary = results.get_summary(dataset_name)

        for method in ["baseline", "global_graph", "diffusion"]:
            if method not in summary:
                continue

            m = summary[method]
            recall = m.get("recall", {}).get("mean", 0)
            mrr = m.get("mrr", {}).get("mean", 0)
            ndcg = m.get("ndcg", {}).get("mean", 0)
            latency = m.get("latency", {}).get("mean", 0) * 1000
            n = m.get("recall", {}).get("n", 0)

            lines.append(f"{dataset_name},{method},{recall:.6f},{mrr:.6f},{ndcg:.6f},{latency:.2f},{n}")

    return "\n".join(lines)


def generate_latex_table(results: BenchmarkResults) -> str:
    """Generate a LaTeX table for papers."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Benchmark Results Across Datasets}",
        "\\label{tab:benchmark_results}",
        "\\begin{tabular}{l|ccc|ccc|ccc}",
        "\\toprule",
        "& \\multicolumn{3}{c|}{Recall@8 (\\%)} & \\multicolumn{3}{c|}{MRR} & \\multicolumn{3}{c}{Latency (ms)} \\\\",
        "Dataset & Base & Graph & Diff & Base & Graph & Diff & Base & Graph & Diff \\\\",
        "\\midrule",
    ]

    for dataset_name in results.metadata["datasets"]:
        summary = results.get_summary(dataset_name)
        if not summary:
            continue

        base = summary.get("baseline", {})
        graph = summary.get("global_graph", {})
        diff = summary.get("diffusion", {})

        # Format values
        def fmt_recall(m): return f"{m.get('recall', {}).get('mean', 0)*100:.1f}"
        def fmt_mrr(m): return f"{m.get('mrr', {}).get('mean', 0):.3f}"
        def fmt_lat(m): return f"{m.get('latency', {}).get('mean', 0)*1000:.0f}"

        # Bold the best recall
        recalls = [base.get('recall', {}).get('mean', 0),
                   graph.get('recall', {}).get('mean', 0),
                   diff.get('recall', {}).get('mean', 0)]
        best_idx = np.argmax(recalls)
        recall_strs = [fmt_recall(base), fmt_recall(graph), fmt_recall(diff)]
        recall_strs[best_idx] = f"\\textbf{{{recall_strs[best_idx]}}}"

        lines.append(
            f"{dataset_name[:12]} & {recall_strs[0]} & {recall_strs[1]} & {recall_strs[2]} "
            f"& {fmt_mrr(base)} & {fmt_mrr(graph)} & {fmt_mrr(diff)} "
            f"& {fmt_lat(base)} & {fmt_lat(graph)} & {fmt_lat(diff)} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(lines)


def generate_markdown_report(results: BenchmarkResults) -> str:
    """Generate a Markdown report."""
    lines = [
        "# Diffusion RAG Benchmark Results",
        "",
        f"Generated: {results.metadata['timestamp']}",
        "",
        "## Per-Dataset Results",
        "",
    ]

    for dataset_name in results.metadata["datasets"]:
        summary = results.get_summary(dataset_name)
        if not summary:
            continue

        lines.append(f"### {dataset_name}")
        lines.append("")
        lines.append("| Method | Recall@8 | MRR | NDCG | Latency (ms) |")
        lines.append("|--------|----------|-----|------|--------------|")

        for method in ["baseline", "global_graph", "diffusion"]:
            if method not in summary:
                continue

            m = summary[method]
            recall = m.get("recall", {}).get("mean", 0) * 100
            mrr = m.get("mrr", {}).get("mean", 0)
            ndcg = m.get("ndcg", {}).get("mean", 0)
            latency = m.get("latency", {}).get("mean", 0) * 1000

            lines.append(f"| {method.capitalize()} | {recall:.2f}% | {mrr:.4f} | {ndcg:.4f} | {latency:.1f} |")

        lines.append("")

    # Aggregate
    lines.append("## Aggregate Summary")
    lines.append("")
    agg_summary = results.get_aggregate_summary()
    lines.append("| Method | Recall@8 | MRR | NDCG | Latency (ms) |")
    lines.append("|--------|----------|-----|------|--------------|")

    for method in ["baseline", "global_graph", "diffusion"]:
        if method not in agg_summary:
            continue

        m = agg_summary[method]
        recall = m.get("recall", {}).get("mean", 0) * 100
        mrr = m.get("mrr", {}).get("mean", 0)
        ndcg = m.get("ndcg", {}).get("mean", 0)
        latency = m.get("latency", {}).get("mean", 0) * 1000

        lines.append(f"| {method.capitalize()} | {recall:.2f}% | {mrr:.4f} | {ndcg:.4f} | {latency:.1f} |")

    # Win/loss
    wins = results.count_wins()
    lines.append("")
    lines.append("## Win/Loss Summary")
    lines.append("")
    for comparison, counts in wins.items():
        lines.append(f"- **{comparison}**: Wins={counts['wins']}, Losses={counts['losses']}, Ties={counts['ties']}")

    return "\n".join(lines)


def save_report(
    results: BenchmarkResults,
    output_dir: Path,
    formats: List[str] = ["table", "json", "csv", "markdown"]
) -> Dict[str, Path]:
    """Save reports in multiple formats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if "table" in formats:
        path = output_dir / f"benchmark_report_{timestamp}.txt"
        path.write_text(generate_table_report(results))
        saved_files["table"] = path

    if "json" in formats:
        path = output_dir / f"benchmark_report_{timestamp}.json"
        path.write_text(generate_json_report(results))
        saved_files["json"] = path

    if "csv" in formats:
        path = output_dir / f"benchmark_report_{timestamp}.csv"
        path.write_text(generate_csv_report(results))
        saved_files["csv"] = path

    if "markdown" in formats:
        path = output_dir / f"benchmark_report_{timestamp}.md"
        path.write_text(generate_markdown_report(results))
        saved_files["markdown"] = path

    if "latex" in formats:
        path = output_dir / f"benchmark_table_{timestamp}.tex"
        path.write_text(generate_latex_table(results))
        saved_files["latex"] = path

    logger.info(f"Saved reports to {output_dir}")
    return saved_files


__all__ = [
    "BenchmarkResults",
    "paired_ttest",
    "bonferroni_correction",
    "compute_confidence_interval",
    "generate_table_report",
    "generate_json_report",
    "generate_csv_report",
    "generate_latex_table",
    "generate_markdown_report",
    "save_report",
]
