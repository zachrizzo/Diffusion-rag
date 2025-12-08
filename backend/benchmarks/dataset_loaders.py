"""
Multi-source dataset loaders for Diffusion RAG benchmarks.

Supports:
- BeIR datasets (direct download)
- HuggingFace datasets
- Local datasets
- Custom/synthetic datasets with noise injection
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dataset_registry import DATASET_REGISTRY, get_dataset_info, get_size_limits

logger = logging.getLogger(__name__)

# Type aliases
PassagesDict = Dict[str, str]  # {passage_id: text}
QueriesDict = Dict[str, Dict[str, Any]]  # {query_id: {query_text: str, relevant_passage_ids: List[str]}}


# =============================================================================
# BeIR Dataset Loader
# =============================================================================

def load_beir_dataset(
    dataset_name: str,
    data_dir: Path,
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Tuple[PassagesDict, QueriesDict]:
    """
    Load a BeIR dataset.

    Args:
        dataset_name: Name of the BeIR dataset (e.g., 'scifact', 'nq', 'hotpotqa')
        data_dir: Directory to download/cache datasets
        max_docs: Maximum number of documents to load (for large datasets)
        max_queries: Maximum number of queries to load

    Returns:
        Tuple of (passages_dict, queries_dict)
    """
    try:
        from beir import util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError:
        raise ImportError("BeIR is required. Install with: pip install beir")

    config = get_dataset_info(dataset_name)
    if config["source"] != "beir":
        raise ValueError(f"{dataset_name} is not a BeIR dataset")

    url = config.get("url") or f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir = data_dir / dataset_name

    if not out_dir.exists():
        logger.info(f"Downloading {dataset_name} dataset...")
        try:
            util.download_and_unzip(url, str(data_dir))
        except Exception as e:
            logger.error(f"Failed to download {dataset_name}: {e}")
            return {}, {}

    logger.info(f"Loading {dataset_name} from {out_dir}...")

    try:
        corpus, queries, qrels = GenericDataLoader(data_folder=str(out_dir)).load(split="test")
    except Exception as e:
        logger.warning(f"Failed to load 'test' split, trying 'dev': {e}")
        try:
            corpus, queries, qrels = GenericDataLoader(data_folder=str(out_dir)).load(split="dev")
        except Exception as e2:
            logger.error(f"Failed to load dataset: {e2}")
            return {}, {}

    # Transform to standard format
    passages_dict: PassagesDict = {}
    count = 0
    for pid, doc in corpus.items():
        if max_docs and count >= max_docs:
            break
        text = doc.get("text", "")
        title = doc.get("title", "")
        if title:
            text = f"{title}\n\n{text}"
        passages_dict[pid] = text
        count += 1

    queries_dict: QueriesDict = {}
    count = 0
    for qid, qtext in queries.items():
        if max_queries and count >= max_queries:
            break
        if qid in qrels:
            relevant_ids = list(qrels[qid].keys())
            # Filter to only include relevant IDs that are in our truncated corpus
            relevant_ids = [rid for rid in relevant_ids if rid in passages_dict]
            if relevant_ids:  # Only include queries with at least one relevant doc
                queries_dict[qid] = {
                    "query_text": qtext,
                    "relevant_passage_ids": relevant_ids
                }
                count += 1

    logger.info(f"Loaded {len(passages_dict)} passages and {len(queries_dict)} queries from {dataset_name}")
    return passages_dict, queries_dict


# =============================================================================
# HuggingFace Dataset Loader
# =============================================================================

def load_huggingface_dataset(
    dataset_name: str,
    data_dir: Optional[Path] = None,
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Tuple[PassagesDict, QueriesDict]:
    """
    Load a HuggingFace dataset and transform to standard format.

    Args:
        dataset_name: Name of the dataset in registry
        data_dir: Optional cache directory
        max_docs: Maximum documents to load
        max_queries: Maximum queries to load

    Returns:
        Tuple of (passages_dict, queries_dict)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("HuggingFace datasets is required. Install with: pip install datasets")

    config = get_dataset_info(dataset_name)
    if config["source"] != "huggingface":
        raise ValueError(f"{dataset_name} is not a HuggingFace dataset")

    hf_path = config["hf_path"]
    hf_config = config.get("hf_config")

    logger.info(f"Loading {dataset_name} from HuggingFace ({hf_path})...")

    try:
        if hf_config:
            ds = load_dataset(hf_path, hf_config, cache_dir=str(data_dir) if data_dir else None)
        else:
            ds = load_dataset(hf_path, cache_dir=str(data_dir) if data_dir else None)
    except Exception as e:
        logger.error(f"Failed to load {dataset_name} from HuggingFace: {e}")
        return {}, {}

    # Handle different dataset structures
    if dataset_name == "2wikimultihop":
        return _transform_2wikimultihop(ds, max_docs, max_queries)
    elif dataset_name == "musique":
        return _transform_musique(ds, max_docs, max_queries)
    elif dataset_name == "locomo":
        return _transform_locomo(ds, max_docs, max_queries)
    elif dataset_name == "convomem":
        return _transform_convomem(ds, max_docs, max_queries)
    elif dataset_name == "ragbench":
        return _transform_ragbench(ds, max_docs, max_queries)
    elif dataset_name == "triviaqa":
        return _transform_triviaqa(ds, max_docs, max_queries)
    elif dataset_name == "webq":
        return _transform_webq(ds, max_docs, max_queries)
    else:
        logger.warning(f"No specific transformer for {dataset_name}, using generic")
        return _transform_generic_hf(ds, max_docs, max_queries)


def _transform_2wikimultihop(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform 2WikiMultihopQA dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "validation" if "validation" in ds else "train"
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        qid = str(item.get("_id", i))
        question = item.get("question", "")

        # Extract supporting facts/contexts
        contexts = item.get("context", [])
        relevant_ids = []

        for ctx_idx, ctx in enumerate(contexts):
            if isinstance(ctx, list) and len(ctx) >= 2:
                title, sentences = ctx[0], ctx[1]
                pid = f"{qid}_ctx_{ctx_idx}"
                text = f"{title}\n\n" + " ".join(sentences) if isinstance(sentences, list) else str(sentences)
                passages[pid] = text
                relevant_ids.append(pid)

        if question and relevant_ids:
            queries[qid] = {
                "query_text": question,
                "relevant_passage_ids": relevant_ids
            }

    if max_docs and len(passages) > max_docs:
        # Truncate passages while keeping relevant ones
        keep_ids = set()
        for q in queries.values():
            keep_ids.update(q["relevant_passage_ids"])
        passages = {k: v for k, v in list(passages.items())[:max_docs] if k in keep_ids or len(keep_ids) < max_docs}

    return passages, queries


def _transform_musique(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform MuSiQue dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "validation" if "validation" in ds else "train"
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        qid = str(item.get("id", i))
        question = item.get("question", "")

        # Extract paragraphs
        paragraphs = item.get("paragraphs", [])
        relevant_ids = []

        for p_idx, para in enumerate(paragraphs):
            if isinstance(para, dict):
                pid = f"{qid}_para_{p_idx}"
                title = para.get("title", "")
                text = para.get("paragraph_text", "")
                if title:
                    text = f"{title}\n\n{text}"
                passages[pid] = text

                # Check if this paragraph is supporting
                if para.get("is_supporting", False):
                    relevant_ids.append(pid)

        if question and relevant_ids:
            queries[qid] = {
                "query_text": question,
                "relevant_passage_ids": relevant_ids
            }

    return passages, queries


def _transform_locomo(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform LoCoMo conversational memory dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "test" if "test" in ds else list(ds.keys())[0]
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        # LoCoMo has conversations and questions about them
        conv_id = str(item.get("conversation_id", i))

        # Store conversation turns as passages
        turns = item.get("conversation", [])
        if isinstance(turns, str):
            turns = [turns]

        for t_idx, turn in enumerate(turns):
            pid = f"{conv_id}_turn_{t_idx}"
            passages[pid] = str(turn)

        # Questions about the conversation
        questions = item.get("questions", [])
        if isinstance(questions, dict):
            questions = [questions]

        for q_idx, q in enumerate(questions):
            if isinstance(q, dict):
                qid = f"{conv_id}_q_{q_idx}"
                query_text = q.get("question", "")
                # Evidence turns are the relevant passages
                evidence = q.get("evidence_turn_indices", [])
                relevant_ids = [f"{conv_id}_turn_{e}" for e in evidence if f"{conv_id}_turn_{e}" in passages]

                if query_text and relevant_ids:
                    queries[qid] = {
                        "query_text": query_text,
                        "relevant_passage_ids": relevant_ids,
                        "conversation_context": " ".join(turns[:3]) if turns else ""  # First 3 turns as context
                    }

    return passages, queries


def _transform_convomem(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform ConvoMem benchmark dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "test" if "test" in ds else list(ds.keys())[0]
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        qid = str(item.get("id", i))

        # ConvoMem structure
        question = item.get("question", "")
        context_messages = item.get("context_messages", [])

        # Store context messages as passages
        relevant_ids = []
        for m_idx, msg in enumerate(context_messages):
            pid = f"{qid}_msg_{m_idx}"
            passages[pid] = str(msg)
            relevant_ids.append(pid)

        if question:
            queries[qid] = {
                "query_text": question,
                "relevant_passage_ids": relevant_ids,
                "category": item.get("category", "unknown")
            }

    return passages, queries


def _transform_ragbench(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform RAGBench industry dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "test" if "test" in ds else list(ds.keys())[0]
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        qid = str(item.get("id", i))
        question = item.get("question", item.get("query", ""))

        # Store retrieved contexts as passages
        contexts = item.get("contexts", item.get("retrieved_contexts", []))
        if isinstance(contexts, str):
            contexts = [contexts]

        relevant_ids = []
        for c_idx, ctx in enumerate(contexts):
            pid = f"{qid}_ctx_{c_idx}"
            passages[pid] = str(ctx)
            relevant_ids.append(pid)

        if question:
            queries[qid] = {
                "query_text": question,
                "relevant_passage_ids": relevant_ids,
                "domain": item.get("domain", "unknown")
            }

    return passages, queries


def _transform_triviaqa(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform TriviaQA dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "validation" if "validation" in ds else "train"
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        qid = str(item.get("question_id", i))
        question = item.get("question", "")

        # Extract search results or entity pages as passages
        search_results = item.get("search_results", {})
        entity_pages = item.get("entity_pages", {})

        relevant_ids = []

        # Process search results
        sr_descriptions = search_results.get("description", [])
        for sr_idx, desc in enumerate(sr_descriptions[:5]):  # Limit to 5
            pid = f"{qid}_sr_{sr_idx}"
            passages[pid] = str(desc)
            relevant_ids.append(pid)

        # Process entity pages
        ep_texts = entity_pages.get("wiki_context", [])
        for ep_idx, text in enumerate(ep_texts[:3]):  # Limit to 3
            pid = f"{qid}_ep_{ep_idx}"
            passages[pid] = str(text)
            relevant_ids.append(pid)

        if question and relevant_ids:
            queries[qid] = {
                "query_text": question,
                "relevant_passage_ids": relevant_ids
            }

    return passages, queries


def _transform_webq(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Transform WebQuestions dataset."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = "test" if "test" in ds else "train"
    data = ds[split]

    # WebQuestions doesn't have passages, just Q&A pairs
    # We'll create pseudo-passages from answers
    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        qid = str(i)
        question = item.get("question", "")
        answers = item.get("answers", [])

        # Create a passage from the answer
        if answers:
            pid = f"{qid}_answer"
            answer_text = answers[0] if isinstance(answers, list) else str(answers)
            passages[pid] = f"The answer is: {answer_text}"

            queries[qid] = {
                "query_text": question,
                "relevant_passage_ids": [pid]
            }

    return passages, queries


def _transform_generic_hf(ds, max_docs: Optional[int], max_queries: Optional[int]) -> Tuple[PassagesDict, QueriesDict]:
    """Generic transformer for unknown HuggingFace datasets."""
    passages: PassagesDict = {}
    queries: QueriesDict = {}

    split = list(ds.keys())[0]
    data = ds[split]

    for i, item in enumerate(data):
        if max_queries and i >= max_queries:
            break

        # Try to find question/query field
        question = item.get("question", item.get("query", item.get("input", "")))

        # Try to find context/passage field
        context = item.get("context", item.get("passage", item.get("document", "")))

        if question and context:
            qid = str(i)
            pid = f"{qid}_ctx"
            passages[pid] = str(context)
            queries[qid] = {
                "query_text": str(question),
                "relevant_passage_ids": [pid]
            }

    return passages, queries


# =============================================================================
# Local Dataset Loader
# =============================================================================

def load_local_dataset(
    file_path: Path,
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Tuple[PassagesDict, QueriesDict]:
    """
    Load a local JSON dataset.

    Expected format:
    {
        "passages": {"id": "text", ...},
        "queries": {"id": {"query_text": "...", "relevant_passage_ids": [...]}, ...}
    }
    """
    logger.info(f"Loading local dataset from {file_path}...")

    with open(file_path, 'r') as f:
        data = json.load(f)

    passages = data.get("passages", {})
    queries = data.get("queries", {})

    # Apply limits
    if max_docs and len(passages) > max_docs:
        passages = dict(list(passages.items())[:max_docs])

    if max_queries and len(queries) > max_queries:
        queries = dict(list(queries.items())[:max_queries])

    # Filter queries to only include those with relevant passages in corpus
    queries = {
        qid: q for qid, q in queries.items()
        if any(rid in passages for rid in q.get("relevant_passage_ids", []))
    }

    logger.info(f"Loaded {len(passages)} passages and {len(queries)} queries")
    return passages, queries


# =============================================================================
# Noise Injection (for robustness testing)
# =============================================================================

def inject_noise(
    passages: PassagesDict,
    queries: QueriesDict,
    noise_type: str,
    noise_ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[PassagesDict, QueriesDict]:
    """
    Inject noise into a dataset for robustness testing.

    Args:
        passages: Original passages
        queries: Original queries
        noise_type: Type of noise ('distracting', 'duplicate', 'counterfactual', 'irrelevant')
        noise_ratio: Ratio of noise passages to add
        seed: Random seed

    Returns:
        Modified (passages, queries) with noise injected
    """
    random.seed(seed)

    passages = dict(passages)  # Copy
    num_noise = int(len(passages) * noise_ratio)

    logger.info(f"Injecting {num_noise} {noise_type} noise passages...")

    if noise_type == "distracting":
        # Add semantically similar but irrelevant passages
        passage_list = list(passages.values())
        for i in range(num_noise):
            # Create a distractor by mixing parts of different passages
            p1, p2 = random.sample(passage_list, 2)
            words1 = p1.split()
            words2 = p2.split()
            mixed = words1[:len(words1)//2] + words2[len(words2)//2:]
            passages[f"noise_distracting_{i}"] = " ".join(mixed)

    elif noise_type == "duplicate":
        # Add near-duplicate passages with minor variations
        passage_items = list(passages.items())
        for i in range(num_noise):
            orig_id, orig_text = random.choice(passage_items)
            # Add minor variation
            words = orig_text.split()
            if len(words) > 5:
                # Swap a few words
                idx1, idx2 = random.sample(range(len(words)), 2)
                words[idx1], words[idx2] = words[idx2], words[idx1]
            passages[f"noise_duplicate_{i}"] = " ".join(words)

    elif noise_type == "counterfactual":
        # Add passages with incorrect entity substitutions
        passage_items = list(passages.items())
        substitutions = [
            ("2023", "2019"), ("Microsoft", "Apple"), ("Python", "Java"),
            ("AI", "blockchain"), ("machine learning", "quantum computing"),
            ("first", "last"), ("increase", "decrease"), ("best", "worst")
        ]
        for i in range(num_noise):
            orig_id, orig_text = random.choice(passage_items)
            text = orig_text
            for old, new in random.sample(substitutions, min(3, len(substitutions))):
                text = text.replace(old, new)
            passages[f"noise_counterfactual_{i}"] = text

    elif noise_type == "irrelevant":
        # Add completely irrelevant passages
        irrelevant_templates = [
            "The weather today is sunny with a chance of rain.",
            "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
            "Breaking news: Local sports team wins championship game.",
            "Recipe: How to make the perfect chocolate chip cookies.",
            "Top 10 vacation destinations for the summer season.",
        ]
        for i in range(num_noise):
            passages[f"noise_irrelevant_{i}"] = random.choice(irrelevant_templates)

    return passages, queries


import subprocess
import os
import glob
import zipfile
import csv

# =============================================================================
# GraphRAG Repo Loader
# =============================================================================

def load_graphrag_repo_dataset(
    dataset_name: str,
    data_dir: Path,
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Tuple[PassagesDict, QueriesDict]:
    """
    Load dataset from Microsoft's GraphRAG benchmarking repo.
    """
    config = get_dataset_info(dataset_name)
    repo_url = f"https://github.com/{config['repo']}.git"
    repo_dir = data_dir / "external" / "graphrag_benchmarks"
    
    # 1. Clone/Update Repo
    if not repo_dir.exists():
        logger.info(f"Cloning {repo_url}...")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["git", "clone", repo_url, str(repo_dir)], check=True)
        except Exception as e:
            logger.error(f"Failed to clone repo: {e}")
            return {}, {}

    # 2. Locate Data
    # Look for the data folder inside the repo
    data_folder = repo_dir / "data"
    
    if not data_folder.exists():
        logger.error(f"Could not find data folder: {data_folder}")
        return {}, {}

    logger.info(f"Loading data from {data_folder}")

    # 3. Load Passages (Transcripts)
    passages: PassagesDict = {}
    
    # Identify the zip file for transcripts
    zip_path = list(data_folder.glob("*Kevin Scott*Text.zip"))
    if not zip_path:
        logger.error("Could not find Kevin Scott transcript zip")
        return {}, {}
        
    zip_file = zip_path[0]
    extract_dir = data_folder / "kevin_scott_transcripts"
    
    if not extract_dir.exists():
        logger.info(f"Extracting {zip_file}...")
        with zipfile.ZipFile(zip_file, 'r') as zf:
            zf.extractall(extract_dir)
            
    # Read extracted text files
    txt_files = list(extract_dir.rglob("*.txt"))
    count = 0
    for txt_file in txt_files:
        if max_docs and count >= max_docs:
            break
        try:
            content = txt_file.read_text(encoding="utf-8", errors="ignore")
            if content.strip():
                pid = txt_file.stem
                passages[pid] = content
                count += 1
        except Exception:
            pass
            
    # 4. Load Queries
    queries: QueriesDict = {}
    q_csv_path = list(data_folder.glob("*Kevin Scott*Questions.csv"))
    
    if not q_csv_path:
        logger.error(f"Could not find Kevin Scott questions CSV. Available: {list(data_folder.iterdir())}")
    else:
        q_file = q_csv_path[0]
        logger.info(f"Loading queries from {q_file}")
        try:
            # Use utf-8-sig to handle BOM (\ufeff)
            with open(q_file, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                logger.info(f"CSV Headers: {reader.fieldnames}")
                count = 0
                for row in reader:
                    if max_queries and count >= max_queries:
                        break
                    
                    # CSV columns: question, ...
                    question = row.get("question_text", row.get("question", row.get("Question", "")))
                    if not question and count < 3:
                        logger.warning(f"Empty question in row: {row}")

                    if question:
                        qid = f"q_{count}"
                        queries[qid] = {
                            "query_text": question,
                            "relevant_passage_ids": [] # No ground truth labels
                        }
                        count += 1
        except Exception as e:
            logger.error(f"Error reading queries: {e}")

    logger.info(f"Loaded {len(passages)} passages and {len(queries)} queries from {dataset_name}")
    return passages, queries


# =============================================================================
# Unified Loader Interface
# =============================================================================

def load_dataset(
    dataset_name: str,
    data_dir: Path,
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Tuple[PassagesDict, QueriesDict]:
    """
    Unified interface to load any dataset from the registry.

    Args:
        dataset_name: Name of dataset in DATASET_REGISTRY
        data_dir: Directory for data storage/caching
        max_docs: Maximum documents to load
        max_queries: Maximum queries to load

    Returns:
        Tuple of (passages_dict, queries_dict)
    """
    config = get_dataset_info(dataset_name)
    source = config["source"]

    # Apply size limits if not specified
    if max_docs is None or max_queries is None:
        size = config.get("size", "medium")
        limits = get_size_limits(size)
        max_docs = max_docs or limits["max_docs"]
        max_queries = max_queries or limits["max_queries"]

    if source == "beir":
        return load_beir_dataset(dataset_name, data_dir, max_docs, max_queries)
    elif source == "huggingface":
        return load_huggingface_dataset(dataset_name, data_dir, max_docs, max_queries)
    elif source == "local":
        local_path = data_dir / config.get("path", "ms_marco_subset.json")
        return load_local_dataset(local_path, max_docs, max_queries)
    elif source == "graphrag_repo":
        return load_graphrag_repo_dataset(dataset_name, data_dir, max_docs, max_queries)
    elif source == "custom":
        logger.warning(f"Custom dataset {dataset_name} requires special handling")
        return {}, {}
    else:
        raise ValueError(f"Unknown source type: {source}")


__all__ = [
    "load_beir_dataset",
    "load_huggingface_dataset",
    "load_local_dataset",
    "load_dataset",
    "inject_noise",
]
