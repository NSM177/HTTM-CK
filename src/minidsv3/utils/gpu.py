"""GPU memory and telemetry utilities."""

from __future__ import annotations

from typing import Any

import torch


def reset_peak_memory(device: torch.device | str | None = None) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_gpu_memory_mb(device: torch.device | str | None = None) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_mb": 0.0, "max_alloc_mb": 0.0, "reserved_mb": 0.0}
    scale = 1.0 / (1024.0 * 1024.0)
    return {
        "alloc_mb": torch.cuda.memory_allocated(device) * scale,
        "max_alloc_mb": torch.cuda.max_memory_allocated(device) * scale,
        "reserved_mb": torch.cuda.memory_reserved(device) * scale,
    }


def get_gpu_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "bf16_supported": False,
        }
    devices = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )
    return {
        "cuda_available": True,
        "cuda_version": torch.version.cuda,
        "device_count": len(devices),
        "devices": devices,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }
