"""Load balancing and language modeling metrics (PLAN.md M1-7 & §10.3)."""

from __future__ import annotations

import math
from typing import Any

import torch


def perplexity(loss: float) -> float:
    return math.exp(min(float(loss), 100.0))


def load_fraction(counts: torch.Tensor) -> torch.Tensor:
    c = counts.float()
    total = c.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return c / total


def maxvio(counts: torch.Tensor) -> float:
    """MaxVio = max_i(load_i) / mean(load) - 1 (Wang et al., arXiv:2408.15664)."""
    c = counts.float()
    mean = c.mean().item()
    if mean <= 0.0:
        return 0.0
    return float(c.max().item() / mean - 1.0)


def cv(counts: torch.Tensor) -> float:
    """Coefficient of variation = std(load) / mean(load)."""
    c = counts.float()
    mean = c.mean().item()
    if mean <= 0.0:
        return 0.0
    std = c.std(unbiased=False).item()
    return float(std / mean)


def utilization(counts: torch.Tensor, threshold: float = 0.5) -> float:
    """Fraction of experts with load >= threshold * mean_load."""
    c = counts.float()
    mean = c.mean().item()
    if mean <= 0.0:
        return 0.0
    active = (c >= threshold * mean).float().mean().item()
    return float(active)


def routing_entropy(counts: torch.Tensor) -> float:
    """Normalized routing entropy in [0, 1]: -sum(p log p) / log(E)."""
    c = counts.float()
    n_experts = c.numel()
    if n_experts <= 1:
        return 1.0
    total = c.sum().item()
    if total <= 0.0:
        return 0.0
    p = (c / total).clamp_min(1e-12)
    ent = -(p * p.log()).sum().item()
    return float(ent / math.log(n_experts))


def compute_layer_lb_metrics(load_counts_per_layer: list[torch.Tensor]) -> dict[str, Any]:
    return {
        "maxvio": [maxvio(c) for c in load_counts_per_layer],
        "cv": [cv(c) for c in load_counts_per_layer],
        "utilization": [utilization(c) for c in load_counts_per_layer],
        "entropy": [routing_entropy(c) for c in load_counts_per_layer],
        "load_fraction": [load_fraction(c).cpu().tolist() for c in load_counts_per_layer],
    }
