import math
import torch

def gini_coefficient(values):
    x = torch.as_tensor(values, dtype=torch.float64).flatten().clamp_min(0)
    if x.numel() == 0 or x.sum() == 0:
        return 0.0
    x = torch.sort(x).values
    n = x.numel()
    idx = torch.arange(1, n + 1, dtype=x.dtype)
    return float((2 * (idx * x).sum() / (n * x.sum())) - (n + 1) / n)

def load_cv(values):
    x = torch.as_tensor(values, dtype=torch.float64).flatten()
    if x.numel() == 0 or x.mean() == 0:
        return 0.0
    return float(x.std(unbiased=False) / x.mean())

def perplexity(loss):
    return math.exp(min(float(loss), 20.0))
