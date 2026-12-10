"""Validation and test evaluation loop (bias frozen, token-weighted loss/ppl)."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from minidsv3.config import ExpConfig
from minidsv3.eval.metrics import compute_layer_lb_metrics, perplexity
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.losses import compute_losses


@torch.no_grad()
def evaluate(
    model: MiniDeepSeekV3,
    loader: DataLoader,
    cfg: ExpConfig,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate model on a fixed loader with router biases frozen."""
    was_training = model.training
    model.eval()

    total_main_loss = 0.0
    total_main_tokens = 0
    depth_count = cfg.mtp.depth + 1
    acc_correct = [0.0 for _ in range(depth_count)]
    acc_tokens = [0 for _ in range(depth_count)]
    global_loads: list[torch.Tensor] | None = None

    use_amp = device.type == "cuda" and cfg.train.amp_dtype in ("fp16", "bf16")
    amp_dtype = torch.float16 if cfg.train.amp_dtype == "fp16" else torch.bfloat16

    batches_seen = 0
    for batch in loader:
        if max_batches is not None and batches_seen >= max_batches:
            break
        tokens = batch.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(tokens, seq_len=cfg.data.seq_len, return_mtp=(cfg.mtp.depth > 0))
            losses = compute_losses(out, tokens, cfg)

        n_tok = int(losses["n_tokens"])
        total_main_loss += float(losses["main_ce"].item()) * n_tok
        total_main_tokens += n_tok

        for d_idx, (acc_val, d_tok) in enumerate(zip(losses["acc_k"], losses["depth_tokens"])):
            acc_correct[d_idx] += float(acc_val) * int(d_tok)
            acc_tokens[d_idx] += int(d_tok)

        if out.moe_stats:
            if global_loads is None:
                global_loads = [s.load_counts.detach().cpu().clone() for s in out.moe_stats]
            else:
                for l_idx, s in enumerate(out.moe_stats):
                    global_loads[l_idx] += s.load_counts.detach().cpu()

        batches_seen += 1

    if was_training:
        model.train()

    val_loss = total_main_loss / max(1, total_main_tokens)
    acc_k = [
        acc_correct[i] / max(1, acc_tokens[i])
        for i in range(depth_count)
    ]
    lb = compute_layer_lb_metrics(global_loads) if global_loads else {
        "maxvio": [],
        "cv": [],
        "utilization": [],
        "entropy": [],
        "load_fraction": [],
    }

    return {
        "val_loss": val_loss,
        "ppl": perplexity(val_loss),
        "acc_k": acc_k,
        "maxvio_global": lb["maxvio"],
        "cv_global": lb["cv"],
        "utilization_global": lb["utilization"],
        "entropy_global": lb["entropy"],
        "load_fraction": lb["load_fraction"],
        "batches_evaluated": batches_seen,
        "tokens_evaluated": total_main_tokens,
    }
