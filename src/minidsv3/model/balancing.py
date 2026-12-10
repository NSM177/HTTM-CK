"""Load balancing: sequence-wise auxiliary loss and auxiliary-loss-free bias updater."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from minidsv3.config import MoEConfig
from minidsv3.model.router import Router


def sequence_wise_aux_loss(
    scores: torch.Tensor,
    topk_idx: torch.Tensor,
    n_experts: int,
    top_k: int,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Compute DeepSeek-V3 complementary sequence-wise balance loss (without alpha).

    L_bal_raw = mean_b [ sum_i f_{i,b} * P_{i,b} ]
    where:
      s'_{i,t} = s_{i,t} / sum_j s_{j,t}
      P_i      = (1 / T) * sum_t s'_{i,t}
      f_i      = (N_r / (K_r * T)) * sum_t 1[i in TopK(t)]

    At perfectly uniform load and scores, L_bal_raw == 1.0 (so alpha * L_bal_raw == alpha).
    """
    with torch.amp.autocast(device_type=scores.device.type, enabled=False):
        scores_fp32 = scores.float()  # [B, T, E]
        bsz, seq_len, n_e = scores_fp32.shape
        if n_e != n_experts:
            raise ValueError(f"Expected {n_experts} experts in scores, got {n_e}")

        s_norm = scores_fp32 / scores_fp32.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_i = s_norm.mean(dim=1)  # [B, E]

        one_hot = F.one_hot(topk_idx, num_classes=n_experts).float().sum(dim=2)  # [B, T, E]
        f_i = (n_experts / float(top_k * seq_len)) * one_hot.sum(dim=1)  # [B, E]

        seq_loss = (f_i * p_i).sum(dim=-1).mean()
    return seq_loss


class BiasBalancer:
    """Base interface for updating router expert biases across micro-batches."""

    def __init__(self, routers: list[Router]) -> None:
        self.routers = routers

    def accumulate(self, layer_id: int, load_counts: torch.Tensor) -> None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return


class NoBiasUpdate(BiasBalancer):
    """Baseline balancer: keeps expert_bias fixed at 0."""

    def accumulate(self, layer_id: int, load_counts: torch.Tensor) -> None:
        return

    def step(self) -> None:
        return


class SignBiasUpdate(BiasBalancer):
    """Auxiliary-loss-free balancer (DeepSeek-V3 §2.1.2 / Wang et al., 2024).

    Accumulates token-assignment counts across all micro-batches in an optimizer step,
    then updates each layer's router bias:
        b_i <- b_i + gamma * sign(mean_load - load_i)
    """

    def __init__(self, routers: list[Router], gamma: float) -> None:
        super().__init__(routers)
        self.gamma = float(gamma)
        self._accum: list[torch.Tensor | None] = [None for _ in routers]

    def accumulate(self, layer_id: int, load_counts: torch.Tensor) -> None:
        if layer_id < 0 or layer_id >= len(self.routers):
            raise IndexError(f"Invalid MoE layer_id {layer_id} for {len(self.routers)} routers")
        counts = load_counts.detach().to(dtype=torch.float32)
        if self._accum[layer_id] is None:
            self._accum[layer_id] = counts.clone()
        else:
            self._accum[layer_id] = self._accum[layer_id] + counts

    @torch.no_grad()
    def step(self) -> None:
        for idx, router in enumerate(self.routers):
            load = self._accum[idx]
            if load is None:
                continue
            mean_load = load.mean()
            diff = mean_load - load
            delta = self.gamma * torch.sign(diff).to(
                device=router.expert_bias.device,
                dtype=router.expert_bias.dtype,
            )
            router.expert_bias.add_(delta)
            self._accum[idx] = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "accum": [None if a is None else a.cpu() for a in self._accum],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.gamma = float(state.get("gamma", self.gamma))
        saved = state.get("accum", [])
        if len(saved) == len(self._accum):
            for idx, a in enumerate(saved):
                if a is None:
                    self._accum[idx] = None
                else:
                    self._accum[idx] = a.to(device=self.routers[idx].expert_bias.device)


def build_balancer(moe_cfg: MoEConfig, routers: list[Router]) -> BiasBalancer:
    if moe_cfg.balancing == "loss_free":
        return SignBiasUpdate(routers=routers, gamma=moe_cfg.bias_gamma)
    return NoBiasUpdate(routers=routers)
