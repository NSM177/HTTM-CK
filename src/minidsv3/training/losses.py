"""Multi-depth cross-entropy loss and top-1 token accuracy."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from minidsv3.config import ExpConfig
from minidsv3.model.transformer import ModelOutput


def get_mtp_lambda(cfg: ExpConfig, step: int = 0) -> float:
    base_lam = float(cfg.mtp.lambda_)
    sched = cfg.mtp.lambda_schedule
    if not sched:
        return base_lam
    decay_start_frac = float(sched.get("decay_start_frac", 0.7))
    end_lambda = float(sched.get("end_lambda", 0.1))
    max_steps = max(1, cfg.train.max_steps)
    if step >= int(max_steps * decay_start_frac):
        return end_lambda
    return base_lam


def token_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> float:
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        mask = targets != ignore_index
        valid = int(mask.sum().item())
        if valid == 0:
            return 0.0
        correct = int(((preds == targets) & mask).sum().item())
        return correct / valid


def compute_losses(
    out: ModelOutput,
    tokens: torch.Tensor,
    cfg: ExpConfig,
    *,
    step: int = 0,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Compute main NTP CE, sequential MTP CE losses, aux loss, total loss, and accuracies.

    Target mapping (PLAN.md §1.3 & M2-5):
      depth 0 (NTP): logits [B, T, V]     -> targets tokens[:, 1 : T + 1]
      depth k (>=1): logits [B, T-k, V]   -> targets tokens[:, 1 + k : T + 1]
    """
    bsz, seq_len, vocab = out.logits.shape
    targets_0 = tokens[:, 1 : seq_len + 1]
    if targets_0.shape != (bsz, seq_len):
        raise ValueError(
            f"tokens must have length >= seq_len + 1 ({seq_len + 1}), got {tokens.size(1)}"
        )

    main_ce = F.cross_entropy(
        out.logits.float().reshape(-1, vocab),
        targets_0.reshape(-1),
        ignore_index=ignore_index,
    )
    acc_k = [token_accuracy(out.logits, targets_0, ignore_index=ignore_index)]
    depth_tokens = [int((targets_0 != ignore_index).sum().item())]

    mtp_ce_k: list[torch.Tensor] = []
    for k, logits_k in enumerate(out.mtp_logits, start=1):
        len_k = logits_k.size(1)
        targets_k = tokens[:, 1 + k : 1 + k + len_k]
        ce_k = F.cross_entropy(
            logits_k.float().reshape(-1, vocab),
            targets_k.reshape(-1),
            ignore_index=ignore_index,
        )
        mtp_ce_k.append(ce_k)
        acc_k.append(token_accuracy(logits_k, targets_k, ignore_index=ignore_index))
        depth_tokens.append(int((targets_k != ignore_index).sum().item()))

    if mtp_ce_k:
        lam = get_mtp_lambda(cfg, step=step)
        mtp_total = (lam / len(mtp_ce_k)) * sum(mtp_ce_k)
    else:
        mtp_total = torch.zeros((), device=main_ce.device, dtype=torch.float32)

    aux = out.aux_loss.float()
    total = main_ce + mtp_total + aux

    return {
        "total": total,
        "main_ce": main_ce,
        "mtp_ce_k": mtp_ce_k,
        "mtp_total": mtp_total,
        "aux": aux,
        "acc_k": acc_k,
        "depth_tokens": depth_tokens,
        "n_tokens": depth_tokens[0],
    }
