"""Evaluate a saved checkpoint on val or test split (run test set ONCE at the end)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from minidsv3.config import ExpConfig
from minidsv3.data.dataset import PackedDataset, make_loader
from minidsv3.eval.evaluate import evaluate
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.checkpoint import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Mini DeepSeek-V3 checkpoint")
    p.add_argument("--checkpoint", required=True, help="Path to best.pt or last.pt")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--dataset-dir", default=None, help="Override dataset_dir")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--out", default=None, help="Optional JSON output path")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt_raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ExpConfig.from_dict(ckpt_raw["config"])
    if args.dataset_dir is not None:
        cfg.data.dataset_dir = args.dataset_dir

    model = MiniDeepSeekV3(cfg).to(device)
    load_checkpoint(args.checkpoint, model=model, restore_rng=False, map_location=device)

    bin_path = Path(cfg.data.dataset_dir) / f"{args.split}.bin"
    ds = PackedDataset(bin_path, seq_len=cfg.data.seq_len, max_mtp_depth=cfg.data.max_mtp_depth)
    loader = make_loader(
        ds,
        batch_size=cfg.train.batch_size,
        seed=cfg.train.seed,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=False,
    )

    result = evaluate(model, loader, cfg, device, max_batches=args.max_batches)
    result["split"] = args.split
    result["checkpoint"] = str(args.checkpoint)
    result["exp_id"] = cfg.exp_id
    result["seed"] = cfg.train.seed

    out_path = Path(args.out) if args.out else Path(args.checkpoint).parent / f"eval_{args.split}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
