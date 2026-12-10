"""Mini DeepSeek-V3 Transformer with MoE and optional sequential MTP."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from minidsv3.config import ExpConfig
from minidsv3.model.block import Block
from minidsv3.model.moe import MoELayer, MoEStats
from minidsv3.model.mtp import MTPStack
from minidsv3.model.norm import RMSNorm
from minidsv3.model.router import Router


@dataclass
class ModelOutput:
    logits: torch.Tensor            # [B, T, V] depth 0 (NTP)
    mtp_logits: list[torch.Tensor]  # list of [B, T-k, V] for k=1..D; empty if depth=0
    aux_loss: torch.Tensor          # scalar fp32 sum across MoE layers
    moe_stats: list[MoEStats]       # one entry per MoE layer


class MiniDeepSeekV3(nn.Module):
    def __init__(self, cfg: ExpConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model
        moecfg = cfg.moe

        self.embed = nn.Embedding(mcfg.vocab_size, mcfg.d_model)
        dense_set = set(moecfg.dense_layers)
        self.blocks = nn.ModuleList(
            [
                Block(
                    model_cfg=mcfg,
                    moe_cfg=moecfg,
                    use_moe=(layer_idx not in dense_set),
                )
                for layer_idx in range(mcfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(mcfg.d_model)
        self.lm_head = nn.Linear(mcfg.d_model, mcfg.vocab_size, bias=False)

        if mcfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        self.mtp: MTPStack | None = (
            MTPStack(depth=cfg.mtp.depth, model_cfg=mcfg, moe_cfg=moecfg)
            if cfg.mtp.depth > 0
            else None
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_routers(self) -> list[Router]:
        routers: list[Router] = []
        for blk in self.blocks:
            if isinstance(blk.ffn, MoELayer):
                routers.append(blk.ffn.router)
        return routers

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        mtp_params = sum(p.numel() for p in self.mtp.parameters()) if self.mtp is not None else 0
        main_total = total - mtp_params

        inactive_experts = 0
        for blk in self.blocks:
            if isinstance(blk.ffn, MoELayer):
                n_inactive = blk.ffn.n_routed - blk.ffn.top_k
                if n_inactive > 0:
                    expert_params = sum(p.numel() for p in blk.ffn.experts[0].parameters())
                    inactive_experts += n_inactive * expert_params

        return {
            "total": total,
            "main_total": main_total,
            "active_per_token": main_total - inactive_experts,
            "mtp_train_only": mtp_params,
        }

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        seq_len: int | None = None,
        return_mtp: bool = True,
    ) -> ModelOutput:
        """Forward pass.

        Args:
            tokens: Token IDs of shape [B, L].
                - During training/eval with PackedDataset, L = seq_len + 1 + max_mtp_depth
                  (or L = seq_len + 1).
                - If seq_len is None: uses cfg.data.seq_len when L > cfg.data.seq_len,
                  otherwise L - 1 if return_mtp and self.mtp is not None, else L.
            seq_len: Explicit main sequence length T (depth-0 input length).
            return_mtp: If False, skips MTP modules (inference mode).
        """
        total_len = tokens.size(1)
        if seq_len is None:
            if total_len == self.cfg.data.seq_len + 1 + self.cfg.data.max_mtp_depth:
                seq_len = self.cfg.data.seq_len
            elif total_len > self.cfg.model.max_seq_len:
                seq_len = self.cfg.model.max_seq_len
            elif return_mtp and self.mtp is not None and total_len > self.cfg.mtp.depth + 1:
                seq_len = total_len - 1
            else:
                seq_len = total_len

        input_ids = tokens[:, :seq_len]
        h = self.embed(input_ids)

        moe_stats: list[MoEStats] = []
        aux_loss = torch.zeros((), device=tokens.device, dtype=torch.float32)

        for blk in self.blocks:
            h, stats = blk(h)
            if stats is not None:
                moe_stats.append(stats)
                aux_loss = aux_loss + stats.aux_loss

        h0 = self.final_norm(h)
        logits = self.lm_head(h0)

        mtp_logits: list[torch.Tensor] = []
        if return_mtp and self.mtp is not None:
            mtp_logits = self.mtp(
                h0=h0,
                tokens=tokens,
                embed=self.embed,
                head=self.lm_head,
            )

        return ModelOutput(
            logits=logits,
            mtp_logits=mtp_logits,
            aux_loss=aux_loss,
            moe_stats=moe_stats,
        )
