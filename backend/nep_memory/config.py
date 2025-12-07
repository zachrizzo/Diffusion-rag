"""Configuration for EGD-RAG default hyperparameters."""
from __future__ import annotations

from pydantic import BaseModel


class EGDConfig(BaseModel):
    init_K: int = 48
    T0: float = 0.07
    k_nn: int = 16
    K_max: int = 256
    T_max: int = 3
    tau_H: float = 1.0
    eps: float = 0.01
    alpha: float = 0.5
    beta: float = 0.35
    gamma: float = 0.15
    lambda_p: float = 0.4
    lambda_r: float = 0.1
    lambda_e: float = 0.05
    decay_global_lambda: float = 1.2e-7

    class Config:
        arbitrary_types_allowed = True


def get_default_config() -> EGDConfig:
    """Return the spec-aligned default configuration."""
    return EGDConfig()


__all__ = ["EGDConfig", "get_default_config"]
