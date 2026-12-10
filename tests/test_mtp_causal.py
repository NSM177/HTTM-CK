"""Unit tests T-M1..T-M4 for sequential MTP causal masking, targets, gradients, and weight sharing."""

from __future__ import annotations

import torch

from minidsv3.config import DataConfig, ExpConfig, MoEConfig, ModelConfig, MTPConfig, TrainConfig
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.losses import compute_losses


def _make_mtp_model(depth: int = 2) -> tuple[ExpConfig, MiniDeepSeekV3]:
    torch.manual_seed(123)
    cfg = ExpConfig(
        exp_id="mtp_test",
        model=ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, max_seq_len=16),
        moe=MoEConfig(n_routed=4, n_shared=1, top_k=2, expert_hidden=64, dense_layers=[0, 1]),
        mtp=MTPConfig(depth=depth, lambda_=0.3),
        train=TrainConfig(),
        data=DataConfig(seq_len=10, max_mtp_depth=2),
    )
    return cfg, MiniDeepSeekV3(cfg)


def test_tm1_causal_perturbation_no_future_leakage() -> None:
    _, model = _make_mtp_model(depth=2)
    model.eval()

    tokens1 = torch.randint(0, 64, (2, 13))
    out1 = model(tokens1, seq_len=10, return_mtp=True)

    # Perturb token at position j = 7
    j = 7
    tokens2 = tokens1.clone()
    tokens2[:, j] = (tokens2[:, j] + 1) % 64
    out2 = model(tokens2, seq_len=10, return_mtp=True)

    # Depth 0: positions i < j must be unchanged
    torch.testing.assert_close(out1.logits[:, :j, :], out2.logits[:, :j, :], atol=1e-5, rtol=1e-5)

    # Depth k (1, 2): positions i < j - k must be unchanged
    for k, (l1, l2) in enumerate(zip(out1.mtp_logits, out2.mtp_logits), start=1):
        limit = j - k
        torch.testing.assert_close(l1[:, :limit, :], l2[:, :limit, :], atol=1e-5, rtol=1e-5)


def test_tm2_depth_k_depends_on_t_i_plus_k() -> None:
    _, model = _make_mtp_model(depth=2)
    model.eval()

    tokens1 = torch.randint(0, 64, (2, 13))
    out1 = model(tokens1, seq_len=10, return_mtp=True)

    i = 3
    for k in (1, 2):
        tokens2 = tokens1.clone()
        tokens2[:, i + k] = (tokens2[:, i + k] + 1) % 64
        out2 = model(tokens2, seq_len=10, return_mtp=True)
        diff = (out1.mtp_logits[k - 1][:, i, :] - out2.mtp_logits[k - 1][:, i, :]).abs().max().item()
        assert diff > 1e-4, f"Expected depth {k} at position {i} to depend on t_{i+k}"


def test_tm3_target_alignment_on_monotonic_sequence() -> None:
    cfg, model = _make_mtp_model(depth=2)
    seq_len = 8
    # Sequence: 0, 1, 2, ..., 10
    tokens = torch.arange(0, 11, dtype=torch.long).unsqueeze(0)
    out = model(tokens, seq_len=seq_len, return_mtp=True)

    # Construct perfect logits predicting t_{i + k + 1} at every depth k
    vocab = cfg.model.vocab_size
    perfect_logits0 = torch.full((1, seq_len, vocab), -10.0)
    for i in range(seq_len):
        perfect_logits0[0, i, i + 1] = 10.0

    perfect_mtp = []
    for k in (1, 2):
        len_k = seq_len - k
        lk = torch.full((1, len_k, vocab), -10.0)
        for i in range(len_k):
            lk[0, i, i + k + 1] = 10.0
        perfect_mtp.append(lk)

    out.logits = perfect_logits0
    out.mtp_logits = perfect_mtp
    losses = compute_losses(out, tokens, cfg)

    assert losses["acc_k"] == [1.0, 1.0, 1.0]
    assert losses["main_ce"].item() < 1e-4
    assert all(ce.item() < 1e-4 for ce in losses["mtp_ce_k"])


def test_tm4_gradients_flow_from_depth2_to_backbone_m1_m2_and_weights_shared() -> None:
    cfg, model = _make_mtp_model(depth=2)
    model.train()

    # Verify MTPStack does not hold duplicate embed/lm_head parameters
    mtp_param_names = [n for n, _ in model.mtp.named_parameters()]
    assert not any("embed" in n or "lm_head" in n for n in mtp_param_names)

    tokens = torch.randint(0, 64, (2, 13))
    out = model(tokens, seq_len=10, return_mtp=True)
    losses = compute_losses(out, tokens, cfg)

    # Backprop ONLY from depth-2 MTP loss
    losses["mtp_ce_k"][1].backward()

    assert model.embed.weight.grad is not None and model.embed.weight.grad.abs().sum() > 0
    assert model.blocks[0].attn.qkv_proj.weight.grad is not None
    assert model.mtp.modules_list[0].proj.weight.grad is not None
    assert model.mtp.modules_list[1].proj.weight.grad is not None
