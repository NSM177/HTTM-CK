"""AdamW optimizer parameter groups and linear-warmup + cosine LR scheduler."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from minidsv3.config import ExpConfig


def build_optimizer(model: nn.Module, cfg: ExpConfig) -> torch.optim.AdamW:
    """Create AdamW with weight decay excluded for norms, biases, and embeddings."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    embed_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters():
                embed_param_ids.add(id(p))

    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if (
            param.ndim < 2
            or id(param) in embed_param_ids
            or "norm" in name.lower()
            or name.endswith(".bias")
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.train.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=cfg.train.lr,
        betas=cfg.train.betas,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: ExpConfig,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(0, int(cfg.train.warmup_steps))
    max_steps = max(1, int(cfg.train.max_steps))
    min_ratio = float(cfg.train.min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step >= max_steps:
            return min_ratio
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
