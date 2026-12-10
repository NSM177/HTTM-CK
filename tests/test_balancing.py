"""Unit tests T-B1..T-B5 for load balancing mechanisms (PLAN.md M1-6)."""

from __future__ import annotations

import torch

from minidsv3.eval.metrics import maxvio
from minidsv3.model.balancing import SignBiasUpdate, sequence_wise_aux_loss
from minidsv3.model.router import Router


def test_tb1_aux_loss_minimum_at_uniform_and_higher_when_skewed() -> None:
    bsz, seq_len, n_e, k = 2, 8, 4, 2
    # Uniform scores and perfectly balanced assignments (each expert chosen 4 times per seq)
    uniform_scores = torch.full((bsz, seq_len, n_e), 0.5)
    uniform_idx = torch.tensor(
        [[[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]]] * bsz,
        dtype=torch.long,
    )
    loss_uniform = sequence_wise_aux_loss(uniform_scores, uniform_idx, n_experts=n_e, top_k=k)
    torch.testing.assert_close(loss_uniform, torch.tensor(1.0), atol=1e-6, rtol=0)

    # Skewed: everyone picks experts 0 and 1, and scores favor 0 and 1
    skewed_scores = torch.tensor([[[0.9, 0.9, 0.1, 0.1]] * seq_len] * bsz)
    skewed_idx = torch.tensor([[[0, 1]] * seq_len] * bsz, dtype=torch.long)
    loss_skewed = sequence_wise_aux_loss(skewed_scores, skewed_idx, n_experts=n_e, top_k=k)
    assert loss_skewed.item() > loss_uniform.item()


def test_tb2_sign_bias_update_directions() -> None:
    router = Router(d_model=8, n_routed=4, top_k=2)
    gamma = 0.01
    balancer = SignBiasUpdate([router], gamma=gamma)

    # mean_load = (10 + 2 + 6 + 6) / 4 = 6.0
    # expert 0: overloaded (10 > 6) -> -gamma
    # expert 1: underloaded (2 < 6) -> +gamma
    # expert 2, 3: exact mean (6 == 6) -> 0
    balancer.accumulate(0, torch.tensor([10, 2, 6, 6], dtype=torch.long))
    balancer.step()

    expected = torch.tensor([-gamma, +gamma, 0.0, 0.0])
    torch.testing.assert_close(router.expert_bias, expected, atol=1e-7, rtol=0)


def test_tb3_grad_accum_updates_once_per_optimizer_step() -> None:
    router = Router(d_model=8, n_routed=4, top_k=2)
    gamma = 0.01
    balancer = SignBiasUpdate([router], gamma=gamma)

    # Micro-batch 1: [8, 0, 4, 4]
    balancer.accumulate(0, torch.tensor([8, 0, 4, 4]))
    # Bias must NOT have changed before step()
    torch.testing.assert_close(router.expert_bias, torch.zeros(4))

    # Micro-batch 2: [0, 8, 4, 4] -> combined [8, 8, 8, 8], perfectly balanced!
    balancer.accumulate(0, torch.tensor([0, 8, 4, 4]))
    balancer.step()
    torch.testing.assert_close(router.expert_bias, torch.zeros(4))


def test_tb4_simulation_bias_reduces_maxvio() -> None:
    torch.manual_seed(42)
    router = Router(d_model=16, n_routed=8, top_k=2)
    # Normal-scale router with a strong bias toward expert 0 on positive-mean inputs
    with torch.no_grad():
        torch.nn.init.normal_(router.gate.weight, mean=0.0, std=0.25)
        router.gate.weight[0] += 0.35

    balancer = SignBiasUpdate([router], gamma=0.002)
    x_eval = torch.randn(512, 16) + 0.5
    initial_vio = maxvio(router(x_eval).load_counts)

    for _ in range(500):
        x = torch.randn(128, 16) + 0.5
        out = router(x)
        balancer.accumulate(0, out.load_counts)
        balancer.step()

    final_vio = maxvio(router(x_eval).load_counts)
    assert initial_vio > 0.5
    assert final_vio < initial_vio * 0.25


def test_tb5_eval_mode_keeps_bias_unchanged() -> None:
    router = Router(d_model=16, n_routed=4, top_k=2)
    with torch.no_grad():
        router.expert_bias.copy_(torch.tensor([0.1, -0.2, 0.05, 0.05]))
    before = router.expert_bias.clone()

    router.eval()
    with torch.no_grad():
        _ = router(torch.randn(32, 16))
    torch.testing.assert_close(router.expert_bias, before)
