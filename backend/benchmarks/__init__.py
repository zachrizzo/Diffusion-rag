"""
Benchmarks for Diffusion RAG

Comprehensive benchmark suite covering:
- Scale testing (small to xlarge datasets)
- Multi-hop reasoning
- Duplicate/redundancy handling
- Noise robustness
- Domain generalization
- Conversational memory
"""

from .dataset_registry import (
    DATASET_REGISTRY,
    PRESETS,
    SIZE_LIMITS,
    get_datasets_by_category,
    get_datasets_by_size,
    get_dataset_info,
    get_preset_datasets,
    list_all_datasets,
    list_all_presets,
    get_size_limits,
)

__all__ = [
    "DATASET_REGISTRY",
    "PRESETS",
    "SIZE_LIMITS",
    "get_datasets_by_category",
    "get_datasets_by_size",
    "get_dataset_info",
    "get_preset_datasets",
    "list_all_datasets",
    "list_all_presets",
    "get_size_limits",
]
