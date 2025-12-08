"""Entropy-guided probability-field diffusion retrieval (edge-less)."""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .config import EGDConfig, get_default_config
from .embeddings import Embedder, cosine
from .models import MemoryItem, MemoryRetrieval
from .store import MemoryStore


def _softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    x = x / max(temperature, 1e-4)
    x = x - x.max()
    exp_x = np.exp(x)
    return exp_x / exp_x.sum()


def _entropy(p: np.ndarray) -> float:
    mask = p > 0
    return float(-np.sum(p[mask] * np.log(p[mask])))


def _recency_weight(mem: MemoryItem, decay_global_lambda: float, lambda_r: float) -> float:
    age = min(mem.age_seconds, mem.last_accessed_age_seconds)
    return math.exp(-(mem.decay_rate + decay_global_lambda + lambda_r) * age)


def entropy_guided_retrieval(
    *,
    store: MemoryStore,
    user_id: str,
    query: str,
    top_m: int = 8,
    config: EGDConfig | None = None,
    user_context: Optional[str] = None,
    query_vector: Optional[List[float]] = None,
) -> List[MemoryRetrieval]:
    """
    Retrieves memories using diffusion.
    
    Args:
        store: The memory store.
        user_id: The user ID.
        query: The user's query text.
        top_m: Number of results to return.
        config: Configuration.
        user_context: Optional context string (e.g., "User is a dev, worked late").
                      If provided, diffusion also flows from this context vector.
        query_vector: Optional pre-computed query embedding (avoids re-embedding).
    """
    cfg = config or get_default_config()
    embedder: Embedder = store.embedder
    
    # Use pre-computed embedding if provided
    q_vec = query_vector if query_vector is not None else embedder.embed(query)
    
    # User Vector: Blend of generic user ID and rich context
    if user_context:
        # If we have context, the "User Vector" becomes a semantic representation of their state
        u_vec = embedder.embed(user_context)
    else:
        # Fallback to simple user ID hash/embedding
        u_vec = embedder.embed(f"user:{user_id}")

    # Seed candidate pool
    # We now search for candidates using BOTH the query AND the context
    # This ensures we pull in "tired" related memories even if the query is just "I'm tired"
    initial_q = store.search(user_id=user_id, query_vector=q_vec, top_k=cfg.init_K)
    
    # If context exists, grab candidates relevant to the context too (e.g. "work", "project")
    initial_c = []
    if user_context:
        initial_c = store.search(user_id=user_id, query_vector=u_vec, top_k=cfg.init_K // 2)
        
    # Merge and deduplicate candidates
    seen_ids = set()
    candidates: List[MemoryItem] = []
    
    for mem, _ in initial_q + initial_c:
        if mem.id not in seen_ids:
            candidates.append(mem)
            seen_ids.add(mem.id)
            
    # Truncate to K_max
    candidates = candidates[: cfg.K_max]
    
    if not candidates:
        return []

    vectors = np.array([np.array(mem.vector or embedder.embed(mem.content)) for mem in candidates], dtype=np.float32)
    sims_to_q = np.array([cosine(q_vec, vec.tolist()) for vec in vectors], dtype=np.float32)
    sims_to_u = np.array([cosine(u_vec, vec.tolist()) for vec in vectors], dtype=np.float32)

    pairwise = vectors @ vectors.T
    neighbor_scores = []
    for i in range(len(candidates)):
        sims = np.delete(pairwise[i], i)
        topk = np.sort(sims)[-cfg.k_nn :] if len(sims) >= cfg.k_nn else sims
        neighbor_scores.append(float(np.mean(topk)) if len(topk) > 0 else 0.0)
    neighbor_scores = np.array(neighbor_scores, dtype=np.float32)

    temperature = cfg.T0
    entropy_val = 0.0
    probabilities = np.ones(len(candidates)) / len(candidates)

    for _ in range(cfg.T_max):
        # The 'gamma' term now explicitly pulls towards the User Context
        blended = cfg.alpha * sims_to_q + cfg.beta * neighbor_scores + cfg.gamma * sims_to_u
        probabilities = _softmax(blended, temperature)
        entropy_val = _entropy(probabilities)
        if entropy_val < cfg.tau_H or probabilities.max() > (1 - cfg.eps):
            break
        temperature = max(temperature * (1 - cfg.eps), 1e-4)

    results: List[MemoryRetrieval] = []
    for prob, mem in zip(probabilities, candidates):
        recency = _recency_weight(mem, cfg.decay_global_lambda, cfg.lambda_r)
        
        # Simplified scoring without entity bonus
        final_score = cfg.lambda_p * prob + recency * cfg.lambda_r
        results.append(MemoryRetrieval(item=mem, score=float(final_score), entropy=float(entropy_val)))

    results.sort(key=lambda r: r.score, reverse=True)
    top = results[:top_m]
    store.update_last_accessed([r.item.id for r in top])
    return top


__all__ = ["entropy_guided_retrieval"]
