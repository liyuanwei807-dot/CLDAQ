from __future__ import annotations

import time
from typing import Dict

import torch
import torch.nn as nn


@torch.no_grad()
def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> Dict[str, float]:
    maxk = max(topk)
    batch = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    out = {}
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        out[f"top{k}"] = float(correct_k.mul_(100.0 / batch).item())
    return out


def model_size_mb(model: nn.Module) -> float:
    """Approximate serialized state_dict size in MB."""
    total = 0
    for p in model.state_dict().values():
        total += p.numel() * p.element_size()
    return total / (1024**2)


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    sample: torch.Tensor,
    warmup: int = 50,
    iters: int = 200,
    device: torch.device | None = None,
) -> float:
    device = device or sample.device
    model.eval()
    sample = sample.to(device)
    model.to(device)
    for _ in range(warmup):
        _ = model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / iters


def peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024**2)
