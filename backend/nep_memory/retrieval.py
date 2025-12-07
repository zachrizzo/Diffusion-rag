"""Entropy-guided probability-field diffusion retrieval (edge-less)."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from .config import EGDConfig, get_default_config
from .embeddings import NEPEmbedder, cosine
from .models import NEP, NEPRetrieval
from .store import NEPStore


def _softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    x = x / max(temperature, 1e-4)
    x = x - x.max()
    exp_x = np.exp(x)
    return exp_x / exp_x.sum()


def _entropy(p: np.ndarray) -> float:
    mask = p > 0
    return float(-np.sum(p[mask] * np.log(p[mask])))


def _recency_weight(nep: NEP, decay_global_lambda: float, lambda_r: float) -> float:
    age = min(nep.age_seconds, nep.last_accessed_age_seconds)
    return math.exp(-(nep.decay_rate + decay_global_lambda + lambda_r) * age)


def entropy_guided_retrieval(
    *,
    store: NEPStore,
    user_id: str,
    query: str,
    top_m: int = 8,
    config: EGDConfig | None = None,
) -> List[NEPRetrieval]:
    cfg = config or get_default_config()
    embedder: NEPEmbedder = store.embedder
    q_vec = embedder.embed(query)
    u_vec = embedder.embed(f"user:{user_id}")

    # Seed candidate pool
    initial = store.search(user_id=user_id, query_vector=q_vec, top_k=cfg.init_K)
    if not initial:
        return []

    candidates: List[NEP] = [nep for nep, _ in initial][: cfg.K_max]
    vectors = np.array([np.array(nep.vector or embedder.embed(nep.canonical_text)) for nep in candidates], dtype=np.float32)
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
        blended = cfg.alpha * sims_to_q + cfg.beta * neighbor_scores + cfg.gamma * sims_to_u
        probabilities = _softmax(blended, temperature)
        entropy_val = _entropy(probabilities)
        if entropy_val < cfg.tau_H or probabilities.max() > (1 - cfg.eps):
            break
        temperature = max(temperature * (1 - cfg.eps), 1e-4)

    results: List[NEPRetrieval] = []
    for prob, nep in zip(probabilities, candidates):
        recency = _recency_weight(nep, cfg.decay_global_lambda, cfg.lambda_r)
        entity_bonus = 0.0
        for ent in nep.entities:
            if ent.label and ent.label.lower() in query.lower():
                entity_bonus += cfg.lambda_e
        final_score = cfg.lambda_p * prob + recency * cfg.lambda_r + entity_bonus
        results.append(NEPRetrieval(nep=nep, score=float(final_score), entropy=float(entropy_val)))

    results.sort(key=lambda r: r.score, reverse=True)
    top = results[:top_m]
    store.update_last_accessed([r.nep.id for r in top])
    return top


__all__ = ["entropy_guided_retrieval"]
