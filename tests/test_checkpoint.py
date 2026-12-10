"""Unit test T-C1: exact checkpoint & resume equivalence (20 continuous vs 10 + 10 steps)."""

from __future__ import annotations

from pathlib import Path

import torch

from minidsv3.config import DataConfig, ExpConfig, MoEConfig, ModelConfig, MTPConfig, TrainConfig
from minidsv3.data.dataset import PackedDataset, create_synthetic_bin
from minidsv3.model.balancing import build_balancer
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.trainer import Trainer
from minidsv3.utils.logging import RunLogger
from minidsv3.utils.seed import seed_everything


def _make_cfg(tmp_path: Path, max_steps: int) -> ExpConfig:
    return ExpConfig(
        exp_id="ckpt_test",
        model=ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, max_seq_len=16),
        moe=MoEConfig(
            n_routed=4,
            n_shared=1,
            top_k=2,
            expert_hidden=64,
            balancing="loss_free",
            aux_alpha=1e-4,
            bias_gamma=0.01,
        ),
        mtp=MTPConfig(depth=2, lambda_=0.3),
        train=TrainConfig(
            seed=42,
            batch_size=4,
            grad_accum=2,
            lr=1e-3,
            warmup_steps=4,
            max_steps=max_steps,
            amp_dtype="fp32",
            eval_every=100,
            log_every=1,
            ckpt_every=10,
            output_dir=str(tmp_path / "runs"),
        ),
        data=DataConfig(
            dataset_dir=str(tmp_path / "data"),
            seq_len=12,
            max_mtp_depth=2,
            num_workers=0,
        ),
    )


def test_tc1_continuous_20_steps_matches_10_plus_resume_10(tmp_path: Path) -> None:
    bin_path = tmp_path / "data" / "train.bin"
    create_synthetic_bin(bin_path, num_tokens=5000, vocab_size=64, seed=99)
    ds = PackedDataset(bin_path, seq_len=12, max_mtp_depth=2)
    device = torch.device("cpu")

    # Run A: 20 continuous steps
    cfg_a = _make_cfg(tmp_path, max_steps=20)
    seed_everything(42)
    model_a = MiniDeepSeekV3(cfg_a)
    bal_a = build_balancer(cfg_a.moe, model_a.get_routers())
    log_a = RunLogger(cfg_a, run_dir=tmp_path / "run_a")
    summary_a = Trainer(cfg_a, model_a, bal_a, ds, None, log_a, device).fit()

    # Run B part 1: 10 steps out of 20 -> saves last.pt
    cfg_b1 = _make_cfg(tmp_path, max_steps=20)
    seed_everything(42)
    model_b = MiniDeepSeekV3(cfg_b1)
    bal_b = build_balancer(cfg_b1.moe, model_b.get_routers())
    log_b1 = RunLogger(cfg_b1, run_dir=tmp_path / "run_b1")
    summary_b1 = Trainer(cfg_b1, model_b, bal_b, ds, None, log_b1, device).fit(
        max_steps_this_run=10
    )

    # Run B part 2: fresh model/trainer resumed from last.pt for steps 11..20
    cfg_b2 = _make_cfg(tmp_path, max_steps=20)
    seed_everything(999)  # intentionally different seed before load_checkpoint restores RNG
    model_b2 = MiniDeepSeekV3(cfg_b2)
    bal_b2 = build_balancer(cfg_b2.moe, model_b2.get_routers())
    log_b2 = RunLogger(cfg_b2, run_dir=tmp_path / "run_b2")
    summary_b2 = Trainer(cfg_b2, model_b2, bal_b2, ds, None, log_b2, device).fit(
        resume_from=summary_b1["last_ckpt_path"]
    )

    assert abs(summary_a["train_loss_final"] - summary_b2["train_loss_final"]) < 1e-6
    for ra, rb in zip(model_a.get_routers(), model_b2.get_routers()):
        torch.testing.assert_close(ra.expert_bias, rb.expert_bias, atol=1e-6, rtol=0)
