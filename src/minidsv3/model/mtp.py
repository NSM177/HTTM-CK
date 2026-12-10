"""Sequential Multi-Token Prediction (MTP) modules (DeepSeek-V3 §2.2)."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from minidsv3.config import MoEConfig, ModelConfig
from minidsv3.model.block import Block
from minidsv3.model.norm import RMSNorm


class MTPModule(nn.Module):
    """Single sequential MTP module at depth k.

    h'^k_i = M_k([RMSNorm(h^{k-1}_i) ; RMSNorm(Emb(t_{i+k}))])
    h^k    = TRM_k(h'^k)   (dense causal Transformer block)
    """

    def __init__(self, model_cfg: ModelConfig, moe_cfg: MoEConfig | None = None) -> None:
        super().__init__()
        d = model_cfg.d_model
        self.h_norm = RMSNorm(d)
        self.emb_norm = RMSNorm(d)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.block = Block(model_cfg=model_cfg, moe_cfg=moe_cfg, use_moe=False)
        self.out_norm = RMSNorm(d)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([self.h_norm(h_prev), self.emb_norm(tok_emb)], dim=-1)
        h_in = self.proj(combined)
        h_out, _ = self.block(h_in)
        return h_out, self.out_norm(h_out)


class MTPStack(nn.Module):
    """Stack of D sequential MTP modules sharing Embedding and Output Head with main model."""

    def __init__(
        self,
        depth: int,
        model_cfg: ModelConfig,
        moe_cfg: MoEConfig | None = None,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.modules_list = nn.ModuleList(
            [MTPModule(model_cfg=model_cfg, moe_cfg=moe_cfg) for _ in range(depth)]
        )

    def forward(
        self,
        h0: torch.Tensor,
        tokens: torch.Tensor,
        embed: Callable[[torch.Tensor], torch.Tensor],
        head: Callable[[torch.Tensor], torch.Tensor],
    ) -> list[torch.Tensor]:
        """Compute sequential MTP logits for depths k = 1..D.

        Args:
            h0: Main model hidden states [B, T, d] (before final norm or after final norm).
            tokens: Token IDs [B, >=T]. Position i at depth k uses tokens[:, i + k].
            embed: Shared token embedding callable (no parameter copy).
            head: Shared output projection callable (no parameter copy).

        Returns:
            List of D tensors, where item (k-1) has shape [B, T - k, V].
        """
        seq_len = h0.size(1)
        if tokens.size(1) < seq_len:
            raise ValueError(
                f"tokens length ({tokens.size(1)}) must be >= h0 seq_len ({seq_len})"
            )

        h = h0
        mtp_logits: list[torch.Tensor] = []
        for k, mtp_mod in enumerate(self.modules_list, start=1):
            if seq_len <= k:
                raise ValueError(f"seq_len ({seq_len}) must be > MTP depth ({k})")
            h_prev = h[:, :-1, :]  # [B, T - k, d]
            tok_emb = embed(tokens[:, k:seq_len])  # [B, T - k, d]
            h, h_normed = mtp_mod(h_prev, tok_emb)
            mtp_logits.append(head(h_normed))
        return mtp_logits
