"""Unit tests for load balancing and language modeling metrics."""

from __future__ import annotations

import math

import torch

from minidsv3.eval.metrics import cv, load_fraction, maxvio, perplexity, routing_entropy, utilization


def test_metrics_hand_calculated() -> None:
    uniform = torch.tensor([10, 10, 10, 10])
    assert abs(maxvio(uniform) - 0.0) < 1e-6
    assert abs(cv(uniform) - 0.0) < 1e-6
    assert abs(utilization(uniform, threshold=0.5) - 1.0) < 1e-6
    assert abs(routing_entropy(uniform) - 1.0) < 1e-6
    torch.testing.assert_close(load_fraction(uniform), torch.full((4,), 0.25))

    # Skewed: [20, 10, 6, 4], mean = 10
    skewed = torch.tensor([20, 10, 6, 4])
    assert abs(maxvio(skewed) - (20 / 10 - 1.0)) < 1e-6  # 1.0
    # 3 of 4 experts have load >= 0.5 * 10 = 5 (20, 10, 6)
    assert abs(utilization(skewed, threshold=0.5) - 0.75) < 1e-6
    assert 0.0 < routing_entropy(skewed) < 1.0
    assert abs(perplexity(2.0) - math.exp(2.0)) < 1e-6
