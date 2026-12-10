"""DeepSeekMoE layer: shared expert(s) + routed SwiGLU experts without token dropping."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from minidsv3.config import MoEConfig
from minidsv3.model.balancing import sequence_wise_aux_loss
from minidsv3.model.ffn import SwiGLUFFN
from minidsv3.model.router import Router


@dataclass
class MoEStats:
    aux_loss: torch.Tensor      # scalar fp32 tensor (already multiplied by aux_alpha)
    load_counts: torch.Tensor   # LongTensor [E] (detached)
    scores_mean: torch.Tensor   # FloatTensor [E] (detached mean sigmoid score per expert)


class MoELayer(nn.Module):
    def __init__(self, d_model: int, moe_cfg: MoEConfig) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_routed = moe_cfg.n_routed
        self.n_shared = moe_cfg.n_shared
        self.top_k = moe_cfg.top_k
        self.aux_alpha = float(moe_cfg.aux_alpha)

        self.router = Router(d_model=d_model, n_routed=self.n_routed, top_k=self.top_k)
        self.experts = nn.ModuleList(
            [SwiGLUFFN(d_model, moe_cfg.expert_hidden) for _ in range(self.n_routed)]
        )
        self.shared_experts = nn.ModuleList(
            [SwiGLUFFN(d_model, moe_cfg.expert_hidden) for _ in range(self.n_shared)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, MoEStats]:
        bsz, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)  # [N, d]

        r_out = self.router(x_flat)

        # Compute sequence-wise auxiliary loss in fp32
        scores_seq = r_out.scores.view(bsz, seq_len, self.n_routed)
        topk_idx_seq = r_out.topk_idx.view(bsz, seq_len, self.top_k)
        if self.aux_alpha > 0.0:
            raw_aux = sequence_wise_aux_loss(
                scores=scores_seq,
                topk_idx=topk_idx_seq,
                n_experts=self.n_routed,
                top_k=self.top_k,
            )
            aux_loss = raw_aux * self.aux_alpha
        else:
            aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)

        # Dispatch tokens to routed experts via index_select / index_add_ (no token dropping)
        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_pos, slot_pos = torch.where(r_out.topk_idx == expert_idx)
            if token_pos.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, token_pos)
            expert_out = expert(expert_in)
            weights = r_out.topk_weight[token_pos, slot_pos].to(dtype=expert_out.dtype).unsqueeze(-1)
            weighted_out = (expert_out * weights).to(dtype=routed_out.dtype)
            routed_out.index_add_(0, token_pos, weighted_out)

        routed_out = routed_out.view(bsz, seq_len, d_model)

        # Add shared expert(s)
        if self.n_shared > 0:
            shared_out = sum(shared(x) for shared in self.shared_experts)
            y = routed_out + shared_out
        else:
            y = routed_out

        stats = MoEStats(
            aux_loss=aux_loss,
            load_counts=r_out.load_counts,
            scores_mean=r_out.scores.mean(dim=0).detach(),
        )
        return y, stats
