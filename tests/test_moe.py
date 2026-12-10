"""Unit tests for MoE dispatch correctness, causal attention, and 1-batch overfit."""

from __future__ import annotations

import torch

from minidsv3.config import DataConfig, ExpConfig, MoEConfig, ModelConfig, MTPConfig, TrainConfig
from minidsv3.model.attention import CausalSelfAttention
from minidsv3.model.moe import MoELayer
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.losses import compute_losses


def test_moe_matches_naive_per_token_loop_and_load_sum() -> None:
    torch.manual_seed(7)
    d_model = 24
    moe_cfg = MoEConfig(n_routed=4, n_shared=1, top_k=2, expert_hidden=48, aux_alpha=0.01)
    moe = MoELayer(d_model=d_model, moe_cfg=moe_cfg)
    moe.eval()

    bsz, seq_len = 3, 5
    x = torch.randn(bsz, seq_len, d_model)
    y, stats = moe(x)

    # Verify total token-assignments == B * T * K
    assert int(stats.load_counts.sum().item()) == bsz * seq_len * moe_cfg.top_k

    # Naive per-token reference implementation
    x_flat = x.reshape(-1, d_model)
    r_out = moe.router(x_flat)
    ref_flat = torch.zeros_like(x_flat)
    for tok_i in range(x_flat.size(0)):
        token_vec = x_flat[tok_i : tok_i + 1]
        acc = torch.zeros_like(token_vec)
        for slot in range(moe_cfg.top_k):
            e_idx = int(r_out.topk_idx[tok_i, slot].item())
            w = r_out.topk_weight[tok_i, slot]
            acc = acc + w * moe.experts[e_idx](token_vec)
        ref_flat[tok_i] = acc.squeeze(0)
    ref_y = ref_flat.view(bsz, seq_len, d_model) + sum(s(x) for s in moe.shared_experts)

    torch.testing.assert_close(y, ref_y, atol=1e-5, rtol=1e-5)


def test_causal_attention_no_future_leakage() -> None:
    torch.manual_seed(3)
    attn = CausalSelfAttention(d_model=32, n_heads=4, max_seq_len=16)
    attn.eval()

    x1 = torch.randn(2, 10, 32)
    x2 = x1.clone()
    x2[:, 6:, :] = torch.randn(2, 4, 32)  # perturb positions >= 6

    y1 = attn(x1)
    y2 = attn(x2)
    torch.testing.assert_close(y1[:, :6, :], y2[:, :6, :], atol=1e-5, rtol=1e-5)


def test_small_model_can_overfit_single_batch() -> None:
    torch.manual_seed(42)
    cfg = ExpConfig(
        exp_id="overfit_test",
        model=ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, max_seq_len=16),
        moe=MoEConfig(n_routed=4, n_shared=1, top_k=2, expert_hidden=64, aux_alpha=0.01),
        mtp=MTPConfig(depth=0, lambda_=0.0),
        train=TrainConfig(lr=5e-3),
        data=DataConfig(seq_len=12, max_mtp_depth=2),
    )
    model = MiniDeepSeekV3(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    tokens = torch.randint(0, 64, (4, 15))

    final_loss = 999.0
    for _ in range(150):
        opt.zero_grad()
        out = model(tokens, seq_len=12)
        losses = compute_losses(out, tokens, cfg)
        losses["total"].backward()
        opt.step()
        final_loss = float(losses["main_ce"].item())
        if final_loss < 0.08:
            break

    assert final_loss < 0.1
