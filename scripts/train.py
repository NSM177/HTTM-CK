"""CLI entrypoint to train Mini DeepSeek-V3 for any experiment config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from minidsv3.config import load_config
from minidsv3.data.dataset import PackedDataset, create_synthetic_bin, make_loader
from minidsv3.data.tokenizer import file_sha256
from minidsv3.model.balancing import build_balancer
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.trainer import Trainer
from minidsv3.utils.logging import RunLogger
from minidsv3.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Mini DeepSeek-V3")
    p.add_argument("--base", required=True, help="Base YAML config (e.g. configs/base.yaml)")
    p.add_argument("--exp", default=None, help="Experiment override YAML (e.g. configs/exp01_aux_ntp.yaml)")
    p.add_argument("--seed", type=int, default=None, help="Override random seed")
    p.add_argument("--max-steps", type=int, default=None, help="Override max_steps")
    p.add_argument("--dataset-dir", default=None, help="Override data.dataset_dir")
    p.add_argument("--output-dir", default=None, help="Override train.output_dir")
    p.add_argument("--resume-from", default=None, help="Checkpoint path to resume from")
    p.add_argument("--run-dir", default=None, help="Explicit run output directory")
    p.add_argument("--synthetic-data", action="store_true", help="Generate synthetic data if missing (for smoke tests)")
    p.add_argument("--device", default=None, help="Device override (cuda/cpu)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cli_overrides: dict[str, dict[str, object]] = {}
    if args.seed is not None:
        cli_overrides.setdefault("train", {})["seed"] = args.seed
    if args.max_steps is not None:
        cli_overrides.setdefault("train", {})["max_steps"] = args.max_steps
    if args.output_dir is not None:
        cli_overrides.setdefault("train", {})["output_dir"] = args.output_dir
    if args.dataset_dir is not None:
        cli_overrides.setdefault("data", {})["dataset_dir"] = args.dataset_dir

    cfg = load_config(args.base, args.exp, cli_overrides=cli_overrides or None)
    seed_everything(cfg.train.seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset_dir = Path(cfg.data.dataset_dir)
    train_bin = dataset_dir / "train.bin"
    val_bin = dataset_dir / "val.bin"

    if args.synthetic_data and (not train_bin.exists() or not val_bin.exists()):
        print(f"Creating synthetic smoke dataset in {dataset_dir}...")
        create_synthetic_bin(train_bin, num_tokens=50000, vocab_size=cfg.model.vocab_size, seed=cfg.train.seed)
        create_synthetic_bin(val_bin, num_tokens=10000, vocab_size=cfg.model.vocab_size, seed=cfg.train.seed + 1)

    data_hash = cfg.data.train_tokens_hash
    meta_path = dataset_dir / "meta.json"
    if not data_hash and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data_hash = meta.get("binaries", {}).get("train", {}).get("sha256", "")

    tok_sha = ""
    if cfg.data.tokenizer_path and Path(cfg.data.tokenizer_path).exists():
        tok_sha = file_sha256(cfg.data.tokenizer_path)

    train_ds = PackedDataset(train_bin, seq_len=cfg.data.seq_len, max_mtp_depth=cfg.data.max_mtp_depth)
    val_ds = PackedDataset(val_bin, seq_len=cfg.data.seq_len, max_mtp_depth=cfg.data.max_mtp_depth)
    val_loader = make_loader(
        val_ds,
        batch_size=cfg.train.batch_size,
        seed=cfg.train.seed,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=False,
    )

    model = MiniDeepSeekV3(cfg)
    balancer = build_balancer(cfg.moe, model.get_routers())
    logger = RunLogger(
        cfg,
        run_dir=args.run_dir,
        data_hash=data_hash,
        tokenizer_sha256=tok_sha,
    )

    param_counts = model.count_parameters()
    print(
        f"[{cfg.exp_id} | seed={cfg.train.seed} | device={device}] "
        f"params total={param_counts['total']:,}, active={param_counts['active_per_token']:,}, "
        f"mtp={param_counts['mtp_train_only']:,}"
    )

    trainer = Trainer(
        cfg=cfg,
        model=model,
        balancer=balancer,
        train_dataset=train_ds,
        val_loader=val_loader,
        logger=logger,
        device=device,
    )
    summary = trainer.fit(resume_from=args.resume_from)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
