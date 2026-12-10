"""Structured local experiment tracking (config, env, metrics.jsonl, summary.json)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from minidsv3.config import ExpConfig
from minidsv3.utils.env_report import collect_env_report

REQUIRED_SUMMARY_FIELDS: tuple[str, ...] = (
    "exp_id",
    "seed",
    "git_commit",
    "total_steps",
    "total_tokens",
    "wallclock_s",
    "train_loss_final",
    "val_loss_best",
    "val_ppl_best",
    "max_mem_alloc_mb",
    "best_ckpt_path",
    "last_ckpt_path",
)


class RunLogger:
    """Manages a single run directory under `runs/<exp_id>_s<seed>_<timestamp>/`."""

    def __init__(
        self,
        cfg: ExpConfig,
        *,
        run_dir: str | Path | None = None,
        data_hash: str = "",
        tokenizer_sha256: str = "",
    ) -> None:
        if run_dir is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            run_name = f"{cfg.exp_id}_s{cfg.train.seed}_{ts}"
            self.run_dir = Path(cfg.train.output_dir) / run_name
        else:
            self.run_dir = Path(run_dir)

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.summary_path = self.run_dir / "summary.json"
        self.env_path = self.run_dir / "env.json"
        self.config_path = self.run_dir / "config.resolved.yaml"

        cfg.save_yaml(self.config_path)
        self.env = collect_env_report(
            data_hash=data_hash or cfg.data.train_tokens_hash,
            tokenizer_sha256=tokenizer_sha256,
        )
        with self.env_path.open("w", encoding="utf-8") as f:
            json.dump(self.env, f, indent=2, ensure_ascii=False)

    def log(self, step: int, record: dict[str, Any]) -> None:
        payload = {"step": step, **record}
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def finalize(self, summary: dict[str, Any]) -> dict[str, Any]:
        missing = [k for k in REQUIRED_SUMMARY_FIELDS if k not in summary]
        if missing:
            raise ValueError(f"summary.json is missing required fields: {missing}")
        with self.summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary
