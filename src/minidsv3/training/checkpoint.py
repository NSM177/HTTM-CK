"""Full-state checkpoint saving and loading for exact Kaggle resume (PLAN.md M2-7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from minidsv3.config import ExpConfig
from minidsv3.model.balancing import BiasBalancer
from minidsv3.utils.seed import get_rng_state, set_rng_state


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    balancer: BiasBalancer,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    data_cursor: int,
    cfg: ExpConfig,
    git_commit: str,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "scheduler": scheduler.state_dict(),
        "balancer": balancer.state_dict(),
        "rng": get_rng_state(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss),
        "data_cursor": int(data_cursor),
        "config": cfg.to_dict(),
        "git_commit": git_commit,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    balancer: BiasBalancer | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if balancer is not None and ckpt.get("balancer") is not None:
        balancer.load_state_dict(ckpt["balancer"])
    if restore_rng and ckpt.get("rng") is not None:
        set_rng_state(ckpt["rng"])
    return ckpt
