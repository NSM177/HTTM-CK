"""Unified Trainer for EXP-01..04 with AMP, grad accum, bias balancer, eval, ckpt, and wallclock guard."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from minidsv3.config import ExpConfig
from minidsv3.data.dataset import PackedDataset, make_loader
from minidsv3.eval.evaluate import evaluate
from minidsv3.eval.metrics import compute_layer_lb_metrics, perplexity
from minidsv3.model.balancing import BiasBalancer
from minidsv3.model.transformer import MiniDeepSeekV3
from minidsv3.training.checkpoint import load_checkpoint, save_checkpoint
from minidsv3.training.losses import compute_losses
from minidsv3.training.optim import build_optimizer, build_scheduler
from minidsv3.utils.gpu import get_gpu_memory_mb, reset_peak_memory
from minidsv3.utils.logging import RunLogger


class Trainer:
    def __init__(
        self,
        cfg: ExpConfig,
        model: MiniDeepSeekV3,
        balancer: BiasBalancer,
        train_dataset: PackedDataset,
        val_loader: DataLoader | None,
        logger: RunLogger,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.balancer = balancer
        self.train_dataset = train_dataset
        self.val_loader = val_loader
        self.logger = logger
        self.device = device

        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg)

        self.use_amp = device.type == "cuda" and cfg.train.amp_dtype in ("fp16", "bf16")
        self.amp_dtype = torch.float16 if cfg.train.amp_dtype == "fp16" else torch.bfloat16
        use_scaler = device.type == "cuda" and cfg.train.amp_dtype == "fp16"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.step = 0
        self.tokens_seen = 0
        self.data_cursor = 0
        self.best_val_loss = math.inf

    def _next_microbatch(self, loader_iter: list[Any]) -> torch.Tensor:
        while True:
            try:
                batch = next(loader_iter[0])
                self.data_cursor += batch.size(0)
                return batch
            except StopIteration:
                # Advance cursor to start of next epoch cleanly
                n = len(self.train_dataset)
                next_epoch_start = ((self.data_cursor + n - 1) // n) * n
                self.data_cursor = next_epoch_start
                new_loader = make_loader(
                    self.train_dataset,
                    batch_size=self.cfg.train.batch_size,
                    seed=self.cfg.train.seed,
                    shuffle=True,
                    num_workers=self.cfg.data.num_workers,
                    start_cursor=self.data_cursor,
                    drop_last=True,
                )
                loader_iter[0] = iter(new_loader)

    def fit(
        self,
        resume_from: str | Path | None = None,
        *,
        max_steps_this_run: int | None = None,
    ) -> dict[str, Any]:
        if resume_from is not None:
            ckpt = load_checkpoint(
                resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scaler=self.scaler,
                scheduler=self.scheduler,
                balancer=self.balancer,
                restore_rng=True,
                map_location=self.device,
            )
            self.step = int(ckpt["step"])
            self.tokens_seen = int(ckpt.get("tokens_seen", 0))
            self.data_cursor = int(ckpt.get("data_cursor", 0))
            self.best_val_loss = float(ckpt.get("best_val_loss", math.inf))

        reset_peak_memory(self.device)
        start_time = time.perf_counter()
        max_wallclock_s = float(self.cfg.train.max_wallclock_min) * 60.0

        train_loader = make_loader(
            self.train_dataset,
            batch_size=self.cfg.train.batch_size,
            seed=self.cfg.train.seed,
            shuffle=True,
            num_workers=self.cfg.data.num_workers,
            start_cursor=self.data_cursor,
            drop_last=True,
        )
        loader_iter = [iter(train_loader)]

        last_ckpt_path = self.logger.run_dir / "last.pt"
        best_ckpt_path = self.logger.run_dir / "best.pt"
        train_loss_final = float("nan")
        stopped_early_wallclock = False
        maxvio_history: list[float] = []

        self.model.train()
        grad_accum = max(1, int(self.cfg.train.grad_accum))
        target_step = self.cfg.train.max_steps
        if max_steps_this_run is not None:
            target_step = min(target_step, self.step + int(max_steps_this_run))

        while self.step < target_step:
            step_t0 = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)

            step_loss_total = 0.0
            step_loss_main = 0.0
            step_loss_aux = 0.0
            step_mtp_losses = [0.0 for _ in range(self.cfg.mtp.depth)]
            step_tokens = 0
            step_loads: list[torch.Tensor] | None = None

            for _ in range(grad_accum):
                batch = self._next_microbatch(loader_iter)
                tokens = batch.to(self.device, non_blocking=True)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    out = self.model(
                        tokens,
                        seq_len=self.cfg.data.seq_len,
                        return_mtp=(self.cfg.mtp.depth > 0),
                    )
                    losses = compute_losses(out, tokens, self.cfg, step=self.step)
                    loss = losses["total"] / float(grad_accum)

                self.scaler.scale(loss).backward()

                # Accumulate expert load counts across micro-batches
                if out.moe_stats:
                    if step_loads is None:
                        step_loads = [s.load_counts.detach().cpu().clone() for s in out.moe_stats]
                    else:
                        for l_idx, s in enumerate(out.moe_stats):
                            step_loads[l_idx] += s.load_counts.detach().cpu()
                    for l_idx, s in enumerate(out.moe_stats):
                        self.balancer.accumulate(l_idx, s.load_counts)

                step_loss_total += float(losses["total"].item()) / float(grad_accum)
                step_loss_main += float(losses["main_ce"].item()) / float(grad_accum)
                step_loss_aux += float(losses["aux"].item()) / float(grad_accum)
                for k_idx, mtp_ce in enumerate(losses["mtp_ce_k"]):
                    step_mtp_losses[k_idx] += float(mtp_ce.item()) / float(grad_accum)
                step_tokens += int(losses["n_tokens"])

            # Gradient clipping & optimizer step
            self.scaler.unscale_(self.optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.cfg.train.grad_clip,
                ).item()
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Auxiliary-loss-free bias update AFTER optimizer.step()
            self.balancer.step()

            self.step += 1
            self.tokens_seen += step_tokens
            train_loss_final = step_loss_main
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            wallclock_s = time.perf_counter() - start_time

            lb = compute_layer_lb_metrics(step_loads) if step_loads else {
                "maxvio": [],
                "cv": [],
                "utilization": [],
                "entropy": [],
                "load_fraction": [],
            }
            if lb["maxvio"]:
                maxvio_history.append(sum(lb["maxvio"]) / len(lb["maxvio"]))

            should_log = (
                self.step % self.cfg.train.log_every == 0
                or self.step == 1
                or self.step == self.cfg.train.max_steps
            )
            should_eval = self.val_loader is not None and (
                self.step % self.cfg.train.eval_every == 0
                or self.step == self.cfg.train.max_steps
            )

            record: dict[str, Any] = {}
            if should_log or should_eval:
                mem = get_gpu_memory_mb(self.device)
                record = {
                    "tokens_seen": self.tokens_seen,
                    "wallclock_s": round(wallclock_s, 3),
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                    "loss_total": step_loss_total,
                    "loss_main": step_loss_main,
                    "loss_aux": step_loss_aux,
                    "grad_norm": grad_norm,
                    "tok_per_s": round(step_tokens / step_dt, 2),
                    "mem_alloc_mb": round(mem["alloc_mb"], 2),
                    "maxvio_batch": lb["maxvio"],
                    "cv": lb["cv"],
                    "utilization": lb["utilization"],
                    "entropy": lb["entropy"],
                    "load_fraction": lb["load_fraction"],
                }
                for k_idx, val_k in enumerate(step_mtp_losses, start=1):
                    record[f"loss_mtp_{k_idx}"] = val_k
                if self.cfg.moe.balancing == "loss_free":
                    record["bias"] = [
                        r.expert_bias.detach().cpu().tolist()
                        for r in self.model.get_routers()
                    ]

            if should_eval and self.val_loader is not None:
                val_res = evaluate(
                    self.model,
                    self.val_loader,
                    self.cfg,
                    self.device,
                    max_batches=self.cfg.train.eval_batches,
                )
                record["val_loss"] = val_res["val_loss"]
                record["val_ppl"] = val_res["ppl"]
                for d_idx, acc in enumerate(val_res["acc_k"]):
                    record[f"val_acc_{d_idx}"] = acc
                record["val_maxvio_global"] = val_res["maxvio_global"]

                if val_res["val_loss"] < self.best_val_loss:
                    self.best_val_loss = float(val_res["val_loss"])
                    save_checkpoint(
                        best_ckpt_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        scaler=self.scaler,
                        scheduler=self.scheduler,
                        balancer=self.balancer,
                        step=self.step,
                        tokens_seen=self.tokens_seen,
                        best_val_loss=self.best_val_loss,
                        data_cursor=self.data_cursor,
                        cfg=self.cfg,
                        git_commit=self.logger.env.get("git_commit", "unknown"),
                    )

            if record:
                self.logger.log(self.step, record)

            if self.step % self.cfg.train.ckpt_every == 0:
                save_checkpoint(
                    last_ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scaler=self.scaler,
                    scheduler=self.scheduler,
                    balancer=self.balancer,
                    step=self.step,
                    tokens_seen=self.tokens_seen,
                    best_val_loss=self.best_val_loss,
                    data_cursor=self.data_cursor,
                    cfg=self.cfg,
                    git_commit=self.logger.env.get("git_commit", "unknown"),
                )

            if max_wallclock_s > 0 and wallclock_s >= max_wallclock_s:
                stopped_early_wallclock = True
                break

        # Always save final last.pt
        save_checkpoint(
            last_ckpt_path,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            scheduler=self.scheduler,
            balancer=self.balancer,
            step=self.step,
            tokens_seen=self.tokens_seen,
            best_val_loss=self.best_val_loss,
            data_cursor=self.data_cursor,
            cfg=self.cfg,
            git_commit=self.logger.env.get("git_commit", "unknown"),
        )
        if not best_ckpt_path.exists():
            best_ckpt_path = last_ckpt_path

        total_wallclock_s = time.perf_counter() - start_time
        mem = get_gpu_memory_mb(self.device)
        best_val = self.best_val_loss if math.isfinite(self.best_val_loss) else train_loss_final
        tail_n = max(1, len(maxvio_history) // 10)
        summary = {
            "exp_id": self.cfg.exp_id,
            "seed": self.cfg.train.seed,
            "git_commit": self.logger.env.get("git_commit", "unknown"),
            "dataset_hash": self.logger.env.get("data_hash", ""),
            "tokenizer_sha256": self.logger.env.get("tokenizer_sha256", ""),
            "param_counts": self.model.count_parameters(),
            "total_steps": self.step,
            "total_tokens": self.tokens_seen,
            "wallclock_s": round(total_wallclock_s, 3),
            "avg_tok_per_s": round(self.tokens_seen / max(1e-6, total_wallclock_s), 2),
            "train_loss_final": train_loss_final,
            "val_loss_best": best_val,
            "val_ppl_best": perplexity(best_val),
            "maxvio_batch_mean": (
                sum(maxvio_history) / len(maxvio_history) if maxvio_history else 0.0
            ),
            "maxvio_batch_last10pct": (
                sum(maxvio_history[-tail_n:]) / len(maxvio_history[-tail_n:])
                if maxvio_history
                else 0.0
            ),
            "max_mem_alloc_mb": round(mem["max_alloc_mb"], 2),
            "stopped_early_wallclock": stopped_early_wallclock,
            "best_ckpt_path": str(best_ckpt_path),
            "last_ckpt_path": str(last_ckpt_path),
        }
        return self.logger.finalize(summary)
