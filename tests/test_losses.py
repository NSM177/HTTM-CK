"""Unit tests for multi-depth loss computation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minidsv3.config import DataConfig, ExpConfig, MoEConfig, ModelConfig, MTPConfig
from minidsv3.model.transformer import ModelOutput
from minidsv3.training.losses import compute_losses


def test_depth_zero_matches_pure_ntp() -> None:
    cfg = ExpConfig(
        model=ModelConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, max_seq_len=16),
        moe=MoEConfig(n_routed=4, top_k=2, expert_hidden=32),
        mtp=MTPConfig(depth=0, lambda_=0.3),
        data=DataConfig(seq_len=8, max_mtp_depth=2),
    )
    logits = torch.randn(2, 8, 32)
    tokens = torch.randint(0, 32, (2, 11))
    out = ModelOutput(logits=logits, mtp_logits=[], aux_loss=torch.tensor(0.05), moe_stats=[])

    res = compute_losses(out, tokens, cfg)
    expected_ce = F.cross_entropy(logits.reshape(-1, 32), tokens[:, 1:9].reshape(-1))
    torch.testing.assert_close(res["main_ce"], expected_ce)
    torch.testing.assert_close(res["mtp_total"], torch.tensor(0.0))
    torch.testing.assert_close(res["total"], expected_ce + 0.05)


def test_multidepth_total_loss_formula() -> None:
    cfg = ExpConfig(
        model=ModelConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, max_seq_len=16),
        moe=MoEConfig(n_routed=4, top_k=2, expert_hidden=32),
        mtp=MTPConfig(depth=2, lambda_=0.3),
        data=DataConfig(seq_len=8, max_mtp_depth=2),
    )
    tokens = torch.randint(0, 32, (2, 11))
    out = ModelOutput(
        logits=torch.randn(2, 8, 32),
        mtp_logits=[torch.randn(2, 7, 32), torch.randn(2, 6, 32)],
        aux_loss=torch.tensor(0.02),
        moe_stats=[],
    )
    res = compute_losses(out, tokens, cfg)
    expected_mtp = (0.3 / 2.0) * (res["mtp_ce_k"][0] + res["mtp_ce_k"][1])
    torch.testing.assert_close(res["mtp_total"], expected_mtp)
    torch.testing.assert_close(res["total"], res["main_ce"] + expected_mtp + 0.02)
