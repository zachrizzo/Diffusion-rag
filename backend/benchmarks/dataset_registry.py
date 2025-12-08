"""
Dataset Registry for Diffusion RAG Benchmarks

Comprehensive collection of datasets organized by testing dimension:
- Scale: Small (5K) to XLarge (8.8M) corpus sizes
- Multi-hop: Connected evidence retrieval
- Duplicate: Near-duplicate and redundancy handling
- Noise: Adversarial robustness testing
- Domain: Cross-domain generalization
- Conversational: Memory and personalization
- Fact: Claim verification
"""

from typing import Dict, List, Any

# =============================================================================
# Dataset Registry
# =============================================================================

DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    # =========================================================================
    # BeIR Datasets (direct download from BEIR)
    # =========================================================================

    # --- Scale: Small ---
    "scifact": {
        "source": "beir",
        "name": "SciFact",
        "description": "Scientific claim verification with evidence",
        "corpus_size": "5K passages",
        "queries": 300,
        "size": "small",
        "category": ["scale", "fact", "domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    },
    "nfcorpus": {
        "source": "beir",
        "name": "NFCorpus (Medical)",
        "description": "Medical/biomedical information retrieval",
        "corpus_size": "3.6K docs",
        "queries": 323,
        "size": "small",
        "category": ["scale", "domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
    },
    "arguana": {
        "source": "beir",
        "name": "ArguAna",
        "description": "Counter-argument retrieval for debate",
        "corpus_size": "8.7K passages",
        "queries": 1406,
        "size": "small",
        "category": ["domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip",
    },
    "climate-fever": {
        "source": "beir",
        "name": "Climate-FEVER",
        "description": "Climate science fact verification",
        "corpus_size": "5.4M passages",
        "queries": 1535,
        "size": "small",
        "category": ["fact", "domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/climate-fever.zip",
    },

    # --- Scale: Medium ---
    "fiqa": {
        "source": "beir",
        "name": "FiQA (Finance)",
        "description": "Financial question answering from StackExchange",
        "corpus_size": "57K docs",
        "queries": 648,
        "size": "medium",
        "category": ["scale", "domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
    },
    "trec-covid": {
        "source": "beir",
        "name": "TREC-COVID",
        "description": "COVID-19 scientific literature retrieval",
        "corpus_size": "171K docs",
        "queries": 50,
        "size": "medium",
        "category": ["domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip",
    },
    "scidocs": {
        "source": "beir",
        "name": "SciDocs",
        "description": "Scientific document retrieval",
        "corpus_size": "25K docs",
        "queries": 1000,
        "size": "medium",
        "category": ["domain"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip",
    },
    "quora": {
        "source": "beir",
        "name": "Quora Duplicate Questions",
        "description": "Duplicate question detection",
        "corpus_size": "523K passages",
        "queries": 10000,
        "size": "medium",
        "category": ["duplicate"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip",
    },

    # --- Scale: Large ---
    "nq": {
        "source": "beir",
        "name": "Natural Questions",
        "description": "Real Google queries with Wikipedia answers - gold standard",
        "corpus_size": "2.6M passages",
        "queries": 3452,
        "size": "large",
        "category": ["scale", "standard"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip",
    },
    "hotpotqa": {
        "source": "beir",
        "name": "HotpotQA",
        "description": "Multi-hop reasoning across Wikipedia documents",
        "corpus_size": "5.2M passages",
        "queries": 7405,
        "size": "large",
        "category": ["multihop", "standard"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/hotpotqa.zip",
    },
    "fever": {
        "source": "beir",
        "name": "FEVER",
        "description": "Fact Extraction and VERification",
        "corpus_size": "5.4M passages",
        "queries": 6666,
        "size": "large",
        "category": ["fact"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fever.zip",
    },
    "dbpedia-entity": {
        "source": "beir",
        "name": "DBPedia-Entity",
        "description": "Entity-centric retrieval with overlapping info",
        "corpus_size": "4.6M passages",
        "queries": 400,
        "size": "large",
        "category": ["duplicate"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/dbpedia-entity.zip",
    },

    # --- Scale: XLarge ---
    "msmarco": {
        "source": "beir",
        "name": "MS MARCO",
        "description": "Microsoft Machine Reading Comprehension - industry standard",
        "corpus_size": "8.8M passages",
        "queries": 6980,
        "size": "xlarge",
        "category": ["scale", "standard"],
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip",
    },

    # =========================================================================
    # HuggingFace Datasets
    # =========================================================================

    # --- Multi-hop Reasoning ---
    "2wikimultihop": {
        "source": "huggingface",
        "name": "2WikiMultihopQA",
        "description": "Bridge entities across Wikipedia articles",
        "hf_path": "THUDM/2wikimultihop",
        "size": "large",
        "category": ["multihop"],
    },
    "musique": {
        "source": "huggingface",
        "name": "MuSiQue",
        "description": "Multi-step compositional QA",
        "hf_path": "dgsliwa/musique-answerable",
        "size": "medium",
        "category": ["multihop"],
    },

    # --- Conversational / Memory ---
    "locomo": {
        "source": "huggingface",
        "name": "LoCoMo",
        "description": "Long-term conversational memory (300 turns, 9K tokens)",
        "hf_path": "letta-ai/locomo-full",
        "size": "medium",
        "category": ["conversational"],
    },
    "convomem": {
        "source": "huggingface",
        "name": "ConvoMem",
        "description": "75K QA pairs - user facts, preferences, temporal changes",
        "hf_path": "Salesforce/ConvoMem",
        "size": "large",
        "category": ["conversational"],
    },

    # --- Industry / RAG-specific ---
    "ragbench": {
        "source": "huggingface",
        "name": "RAGBench",
        "description": "100K examples across 5 industry domains",
        "hf_path": "rungalileo/ragbench",
        "size": "large",
        "category": ["industry"],
    },

    # --- Standard QA ---
    "triviaqa": {
        "source": "huggingface",
        "name": "TriviaQA",
        "description": "Trivia question answering",
        "hf_path": "trivia_qa",
        "hf_config": "rc",
        "size": "large",
        "category": ["standard"],
    },
    "webq": {
        "source": "huggingface",
        "name": "WebQuestions",
        "description": "Questions from Google Suggest API",
        "hf_path": "web_questions",
        "size": "small",
        "category": ["standard"],
    },

    # =========================================================================
    # GraphRAG Paper Datasets
    # =========================================================================
    "kevin_scott_podcast": {
        "source": "graphrag_repo",
        "name": "Kevin Scott Podcast",
        "description": "Microsoft GraphRAG paper dataset - Tech interviews",
        "repo": "microsoft/graphrag-benchmarking-datasets",
        "path": "data/kevin_scott_podcast",
        "size": "medium",
        "category": ["graphrag_paper", "conversational"],
    },

    # =========================================================================
    # Noise / Adversarial Datasets (Custom Loaders)
    # =========================================================================
    "magic-mushroom": {
        "source": "custom",
        "name": "Magic Mushroom",
        "description": "Controlled noise testbed - distracting, low quality, irrelevant",
        "size": "medium",
        "category": ["noise"],
        "noise_types": ["distracting", "low_quality", "inconsequential", "irrelevant"],
    },
    "noiserbench": {
        "source": "custom",
        "name": "NoiserBench",
        "description": "7 linguistic noise types for robustness testing",
        "size": "medium",
        "category": ["noise"],
        "noise_types": ["lexical", "syntactic", "semantic", "factual", "temporal", "entity", "negation"],
    },
}

# =============================================================================
# Preset Configurations
# =============================================================================

PRESETS: Dict[str, List[str]] = {
    # Standard academic benchmarks (default)
    "standard": ["scifact", "nfcorpus", "hotpotqa"],

    # Multi-hop reasoning focus (tests diffusion's connected retrieval)
    "multihop": ["hotpotqa", "2wikimultihop", "musique"],

    # Domain generalization
    "domain": ["nfcorpus", "fiqa", "trec-covid", "scidocs", "arguana"],

    # Conversational memory (tests user context personalization)
    "conversational": ["locomo", "convomem"],

    # Scale stress test (small → xlarge)
    "scale": ["scifact", "nfcorpus", "fiqa", "nq", "msmarco"],

    # Duplicate/redundancy handling
    "duplicate": ["quora", "dbpedia-entity"],

    # Fact verification
    "fact": ["scifact", "fever", "climate-fever"],

    # Noise robustness (inject noise into real datasets)
    "noise": ["scifact", "nfcorpus"],

    # Full comprehensive benchmark
    "full": [
        "nq", "hotpotqa", "msmarco", "scifact",
        "nfcorpus", "fiqa", "fever", "dbpedia-entity"
    ],

    # Publication-ready (most important academic benchmarks)
    "publication": [
        "nq", "hotpotqa", "msmarco",
        "scifact", "nfcorpus", "fiqa",
        "fever", "trec-covid"
    ],

    # GraphRAG Paper Replication
    "graphrag_paper": ["kevin_scott_podcast"],
}

# =============================================================================
# Size Limits (for controlling benchmark runtime)
# =============================================================================

SIZE_LIMITS: Dict[str, Dict[str, int]] = {
    "small": {"max_docs": 10000, "max_queries": 500},
    "medium": {"max_docs": 50000, "max_queries": 1000},
    "large": {"max_docs": 100000, "max_queries": 2000},
    "xlarge": {"max_docs": 200000, "max_queries": 5000},
}

# =============================================================================
# Helper Functions
# =============================================================================

def get_datasets_by_category(category: str) -> List[str]:
    """Get all dataset names in a category."""
    return [
        name for name, config in DATASET_REGISTRY.items()
        if category in config.get("category", [])
    ]

def get_datasets_by_size(size: str) -> List[str]:
    """Get all dataset names of a specific size."""
    return [
        name for name, config in DATASET_REGISTRY.items()
        if config.get("size") == size
    ]

def get_dataset_info(name: str) -> Dict[str, Any]:
    """Get full configuration for a dataset."""
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[name]

def get_preset_datasets(preset: str) -> List[str]:
    """Get list of datasets for a preset."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(PRESETS.keys())}")
    return PRESETS[preset]

def list_all_datasets() -> List[str]:
    """List all available dataset names."""
    return list(DATASET_REGISTRY.keys())

def list_all_presets() -> List[str]:
    """List all available preset names."""
    return list(PRESETS.keys())

def get_size_limits(size: str) -> Dict[str, int]:
    """Get corpus/query limits for a size category."""
    return SIZE_LIMITS.get(size, SIZE_LIMITS["medium"])


# =============================================================================
# Dataset Categories Description (for documentation)
# =============================================================================

CATEGORY_DESCRIPTIONS = {
    "scale": "Tests performance across different corpus sizes (5K to 8.8M)",
    "standard": "Industry-standard RAG benchmarks for academic comparison",
    "multihop": "Multi-hop reasoning - tests connected evidence retrieval",
    "domain": "Domain-specific datasets for generalization testing",
    "duplicate": "Near-duplicate and redundancy handling",
    "noise": "Adversarial robustness to distractors and noise",
    "conversational": "Long-term memory and personalization",
    "fact": "Claim verification and fact-checking",
    "industry": "Real-world industry application scenarios",
}
