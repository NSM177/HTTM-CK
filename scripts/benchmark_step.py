"""Benchmark step latency, tok/s, and peak GPU memory across model/training grids (PLAN.md M3-6)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from minidsv3.config import load_config
from minidsv3.model.balancing import build_balancer
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.losses import compute_losses
from minidsv3.training.optim import build_optimizer
from minidsv3.utils.gpu import get_gpu_memory_mb, reset_peak_memory


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark Mini DeepSeek-V3 step throughput and memory")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--exp", default=None)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    return p.parse_args()


def benchmark_single(cfg, device: torch.device, warmup: int, steps: int) -> dict[str, object]:
    model = MiniDeepSeekV3(cfg).to(device)
    balancer = build_balancer(cfg.moe, model.get_routers())
    optimizer = build_optimizer(model, cfg)

    use_amp = device.type == "cuda" and cfg.train.amp_dtype in ("fp16", "bf16")
    amp_dtype = torch.float16 if cfg.train.amp_dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and cfg.train.amp_dtype == "fp16"))

    chunk_len = cfg.data.seq_len + 1 + cfg.data.max_mtp_depth
    tokens = torch.randint(0, cfg.model.vocab_size, (cfg.train.batch_size, chunk_len), device=device)

    model.train()
    reset_peak_memory(device)

    def _run_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.train.grad_accum):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(tokens, seq_len=cfg.data.seq_len, return_mtp=(cfg.mtp.depth > 0))
                losses = compute_losses(out, tokens, cfg)
                loss = losses["total"] / float(cfg.train.grad_accum)
            scaler.scale(loss).backward()
            for l_idx, s in enumerate(out.moe_stats):
                balancer.accumulate(l_idx, s.load_counts)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        balancer.step()

    for _ in range(warmup):
        _run_step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(steps):
        _run_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    tokens_per_step = cfg.train.batch_size * cfg.train.grad_accum * cfg.data.seq_len
    ms_per_step = (dt / steps) * 1000.0
    tok_per_s = (tokens_per_step * steps) / max(1e-9, dt)
    mem = get_gpu_memory_mb(device)

    return {
        "exp_id": cfg.exp_id,
        "device": str(device),
        "d_model": cfg.model.d_model,
        "n_layers": cfg.model.n_layers,
        "n_routed": cfg.moe.n_routed,
        "top_k": cfg.moe.top_k,
        "seq_len": cfg.data.seq_len,
        "batch_size": cfg.train.batch_size,
        "grad_accum": cfg.train.grad_accum,
        "mtp_depth": cfg.mtp.depth,
        "balancing": cfg.moe.balancing,
        "param_counts": model.count_parameters(),
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": round(tok_per_s, 2),
        "max_mem_alloc_mb": round(mem["max_alloc_mb"], 2),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = load_config(args.config, args.exp)
    res = benchmark_single(cfg, device=device, warmup=args.warmup, steps=args.steps)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
