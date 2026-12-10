"""Environment and git metadata collection for reproducible runs."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from minidsv3.utils.gpu import get_gpu_info


def get_git_commit(cwd: str | Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def get_git_dirty(cwd: str | Path | None = None) -> bool | None:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return len(out) > 0
    except Exception:
        return None


def collect_env_report(
    *,
    data_hash: str = "",
    tokenizer_sha256: str = "",
) -> dict[str, Any]:
    disk_usage = shutil.disk_usage(os.getcwd())
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "gpu": get_gpu_info(),
        "disk_free_gb": round(disk_usage.free / (1024**3), 2),
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
        "data_hash": data_hash,
        "tokenizer_sha256": tokenizer_sha256,
    }
