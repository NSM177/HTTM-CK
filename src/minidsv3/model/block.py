"""Transformer Decoder Block supporting either dense SwiGLU FFN or MoE."""

from __future__ import annotations

import torch
import torch.nn as nn

from minidsv3.config import MoEConfig, ModelConfig
from minidsv3.model.attention import CausalSelfAttention
from minidsv3.model.ffn import SwiGLUFFN
from minidsv3.model.moe import MoELayer, MoEStats
from minidsv3.model.norm import RMSNorm


class Block(nn.Module):
    def __init__(
        self,
        model_cfg: ModelConfig,
        moe_cfg: MoEConfig | None = None,
        *,
        use_moe: bool = False,
        dense_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.use_moe = use_moe
        self.attn_norm = RMSNorm(model_cfg.d_model)
        self.attn = CausalSelfAttention(
            d_model=model_cfg.d_model,
            n_heads=model_cfg.n_heads,
            max_seq_len=model_cfg.max_seq_len,
            rope_theta=model_cfg.rope_theta,
        )
        self.ffn_norm = RMSNorm(model_cfg.d_model)
        if use_moe:
            if moe_cfg is None:
                raise ValueError("moe_cfg is required when use_moe=True")
            self.ffn: nn.Module = MoELayer(model_cfg.d_model, moe_cfg)
        else:
            hidden = dense_hidden if dense_hidden is not None else (
                moe_cfg.expert_hidden * 2 if moe_cfg is not None else model_cfg.d_model * 4
            )
            self.ffn = SwiGLUFFN(model_cfg.d_model, hidden)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, MoEStats | None]:
        x = x + self.attn(self.attn_norm(x))
        if self.use_moe:
            ffn_out, stats = self.ffn(self.ffn_norm(x))
            x = x + ffn_out
            return x, stats
        x = x + self.ffn(self.ffn_norm(x))
        return x, None
