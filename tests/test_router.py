"""Unit tests T-R1..T-R4 for sigmoid Top-K Router (PLAN.md M1-6)."""

from __future__ import annotations

import torch

from minidsv3.model.router import Router


def test_tr1_topk_distinct_and_weights_sum_to_one() -> None:
    torch.manual_seed(0)
    router = Router(d_model=32, n_routed=8, top_k=2)
    x = torch.randn(64, 32)
    out = router(x)

    assert out.topk_idx.shape == (64, 2)
    assert out.topk_weight.shape == (64, 2)
    # Distinct experts per token
    assert (out.topk_idx[:, 0] != out.topk_idx[:, 1]).all()
    # Weights sum to 1
    torch.testing.assert_close(out.topk_weight.sum(dim=-1), torch.ones(64), atol=1e-6, rtol=0)


def test_tr2_bias_changes_selection_but_not_weights() -> None:
    torch.manual_seed(1)
    router = Router(d_model=16, n_routed=4, top_k=2)
    x = torch.randn(8, 16)

    # Set a very large bias on expert 3 so it must be selected for every token
    with torch.no_grad():
        router.expert_bias.zero_()
        router.expert_bias[3] = 100.0

    out = router(x)
    assert (out.topk_idx == 3).any(dim=-1).all()

    # Hand-compute expected weights purely from raw sigmoid scores s (NO bias!)
    raw_scores = torch.sigmoid(x @ router.gate.weight.T)
    sel_scores = raw_scores.gather(dim=-1, index=out.topk_idx)
    expected_weights = sel_scores / sel_scores.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out.topk_weight, expected_weights, atol=1e-6, rtol=1e-6)


def test_tr3_bias_has_no_grad_and_in_state_dict() -> None:
    router = Router(d_model=16, n_routed=4, top_k=2)
    x = torch.randn(10, 16, requires_grad=True)
    out = router(x)
    loss = out.topk_weight.sum()
    loss.backward()

    assert router.expert_bias.grad is None
    assert id(router.expert_bias) not in {id(p) for p in router.parameters()}
    assert "expert_bias" not in dict(router.named_parameters())
    assert "expert_bias" in router.state_dict()


def test_tr4_router_computes_in_fp32_under_autocast() -> None:
    router = Router(d_model=16, n_routed=4, top_k=2)
    x = torch.randn(12, 16)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = router(x)
    assert out.scores.dtype == torch.float32
    assert out.topk_weight.dtype == torch.float32
