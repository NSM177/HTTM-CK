"""Configuration dataclasses and YAML loader/validator for Mini DeepSeek-V3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ALLOWED_EXP_OVERRIDES: dict[str, set[str]] = {
    "moe": {"balancing", "aux_alpha", "bias_gamma"},
    "mtp": {"depth", "lambda_", "lambda_schedule"},
}
ALLOWED_TOP_LEVEL_EXP_KEYS: set[str] = {"exp_id", "moe", "mtp"}


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")


@dataclass
class MoEConfig:
    n_routed: int = 8
    n_shared: int = 1
    top_k: int = 2
    expert_hidden: int = 512
    dense_layers: list[int] = field(default_factory=list)
    balancing: str = "aux"  # "aux" | "loss_free"
    aux_alpha: float = 0.01
    bias_gamma: float = 0.001

    def __post_init__(self) -> None:
        if self.balancing not in ("aux", "loss_free"):
            raise ValueError(f"Unsupported balancing mode: {self.balancing!r}")
        if self.top_k < 1 or self.top_k > self.n_routed:
            raise ValueError(
                f"top_k ({self.top_k}) must be in [1, n_routed={self.n_routed}]"
            )


@dataclass
class MTPConfig:
    depth: int = 0  # 0 = NTP
    lambda_: float = 0.3
    lambda_schedule: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.depth < 0:
            raise ValueError(f"mtp.depth must be >= 0, got {self.depth}")


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    grad_accum: int = 1
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 10000
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    amp_dtype: str = "fp16"  # "fp16" | "bf16" | "fp32"
    eval_every: int = 500
    eval_batches: int = 50
    log_every: int = 50
    progress_every_s: float = 30.0  # console-only "step X/Y" line between log steps (0 = off)
    ckpt_every: int = 1000
    max_wallclock_min: float = 510.0
    output_dir: str = "runs"

    def __post_init__(self) -> None:
        if isinstance(self.betas, list):
            self.betas = (float(self.betas[0]), float(self.betas[1]))
        if self.amp_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError(f"Unsupported amp_dtype: {self.amp_dtype!r}")


@dataclass
class DataConfig:
    dataset_dir: str = "data_cache/tinystories"
    seq_len: int = 256
    max_mtp_depth: int = 2
    tokenizer_path: str = "artifacts/tokenizer.json"
    train_tokens_hash: str = ""
    num_workers: int = 2


@dataclass
class ExpConfig:
    exp_id: str = "base"
    model: ModelConfig = field(default_factory=ModelConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    mtp: MTPConfig = field(default_factory=MTPConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self) -> None:
        if self.mtp.depth > self.data.max_mtp_depth:
            raise ValueError(
                f"mtp.depth ({self.mtp.depth}) > data.max_mtp_depth ({self.data.max_mtp_depth})"
            )
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"data.seq_len ({self.data.seq_len}) > model.max_seq_len ({self.model.max_seq_len})"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["train"]["betas"] = list(self.train.betas)
        return d

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExpConfig:
        return cls(
            exp_id=raw.get("exp_id", "base"),
            model=ModelConfig(**raw.get("model", {})),
            moe=MoEConfig(**raw.get("moe", {})),
            mtp=MTPConfig(**raw.get("mtp", {})),
            train=TrainConfig(**raw.get("train", {})),
            data=DataConfig(**raw.get("data", {})),
        )


def validate_exp_override(override: dict[str, Any]) -> None:
    """Enforce PLAN.md §9.1: exp0X.yaml may only override allowed moe/mtp fields."""
    if not isinstance(override, dict):
        raise ValueError("Experiment override YAML must be a mapping")
    for key, val in override.items():
        if key not in ALLOWED_TOP_LEVEL_EXP_KEYS:
            raise ValueError(
                f"Disallowed top-level key {key!r} in experiment override. "
                f"Allowed keys: {sorted(ALLOWED_TOP_LEVEL_EXP_KEYS)}"
            )
        if key in ALLOWED_EXP_OVERRIDES:
            if not isinstance(val, dict):
                raise ValueError(f"Section {key!r} in override must be a mapping")
            bad = set(val.keys()) - ALLOWED_EXP_OVERRIDES[key]
            if bad:
                raise ValueError(
                    f"Disallowed keys {sorted(bad)} under {key!r} in experiment override. "
                    f"Allowed: {sorted(ALLOWED_EXP_OVERRIDES[key])}"
                )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(
    base_path: str | Path,
    exp_path: str | Path | None = None,
    *,
    strict_exp_override: bool = True,
    cli_overrides: dict[str, Any] | None = None,
) -> ExpConfig:
    """Load base YAML config, optionally merge an experiment override and CLI overrides."""
    with Path(base_path).open("r", encoding="utf-8") as f:
        raw_base = yaml.safe_load(f) or {}

    merged = raw_base
    if exp_path is not None:
        with Path(exp_path).open("r", encoding="utf-8") as f:
            raw_exp = yaml.safe_load(f) or {}
        if strict_exp_override:
            validate_exp_override(raw_exp)
        merged = _deep_merge(merged, raw_exp)

    if cli_overrides:
        merged = _deep_merge(merged, cli_overrides)

    return ExpConfig.from_dict(merged)
