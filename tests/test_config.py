"""Tests for YAML config loading and strict experiment override validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from minidsv3.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "exp_file,expected_bal,expected_depth",
    [
        ("exp01_aux_ntp.yaml", "aux", 0),
        ("exp02_free_ntp.yaml", "loss_free", 0),
        ("exp03_aux_mtp.yaml", "aux", 2),
        ("exp04_free_mtp.yaml", "loss_free", 2),
    ],
)
def test_load_all_exp_configs(exp_file: str, expected_bal: str, expected_depth: int) -> None:
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs" / exp_file)
    assert cfg.moe.balancing == expected_bal
    assert cfg.mtp.depth == expected_depth


def test_disallowed_exp_override_raises(tmp_path: Path) -> None:
    bad_exp = tmp_path / "bad_exp.yaml"
    bad_exp.write_text(
        yaml.safe_dump({"exp_id": "bad", "train": {"lr": 0.5}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Disallowed top-level key"):
        load_config(ROOT / "configs/base.yaml", bad_exp)

    bad_moe_exp = tmp_path / "bad_moe_exp.yaml"
    bad_moe_exp.write_text(
        yaml.safe_dump({"exp_id": "bad2", "moe": {"n_routed": 16}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Disallowed keys"):
        load_config(ROOT / "configs/base.yaml", bad_moe_exp)
