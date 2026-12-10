"""Sigmoid Top-K Router with auxiliary-loss-free bias buffer (DeepSeek-V3 §2.1.2)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouterOutput:
    topk_idx: torch.Tensor      # LongTensor [N, K]
    topk_weight: torch.Tensor   # FloatTensor [N, K] (fp32, from s WITHOUT bias, sums to 1)
    scores: torch.Tensor        # FloatTensor [N, E] (fp32, sigmoid scores for aux loss)
    load_counts: torch.Tensor   # LongTensor [E] (detached token-assignment counts)


class Router(nn.Module):
    """DeepSeek-V3 style sigmoid router.

    - Affinity scores: s_{i,t} = sigmoid(u_t^T e_i), computed in fp32.
    - Top-K selection: uses (s_{i,t} + b_i), where b_i is a non-gradient buffer.
    - Gating weights: g_{i,t} = s_{i,t} / sum_{j in TopK} s_{j,t} (NO bias).
    """

    def __init__(self, d_model: int, n_routed: int, top_k: int, eps: float = 1e-9) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_routed = n_routed
        self.top_k = top_k
        self.eps = eps

        self.gate = nn.Linear(d_model, n_routed, bias=False)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> RouterOutput:
        # Always run router math in fp32 even under fp16/bf16 autocast.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            w_fp32 = self.gate.weight.float()
            logits = F.linear(x_fp32, w_fp32)  # [N, E]
            scores = torch.sigmoid(logits)  # [N, E], fp32

            # Bias affects selection ONLY, never the combination weights.
            selection_scores = scores.detach() + self.expert_bias.float().unsqueeze(0)
            topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1).indices  # [N, K]

            selected_scores = scores.gather(dim=-1, index=topk_idx)  # [N, K]
            denom = selected_scores.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            topk_weight = selected_scores / denom  # [N, K], fp32

            load_counts = torch.bincount(
                topk_idx.reshape(-1),
                minlength=self.n_routed,
            ).detach()

        return RouterOutput(
            topk_idx=topk_idx,
            topk_weight=topk_weight,
            scores=scores,
            load_counts=load_counts,
        )
