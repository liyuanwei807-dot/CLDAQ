"""Layer sensitivity estimation and mixed-precision bit allocation."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerSensitivityEstimator:
    """
    Estimate per-layer sensitivity using activation change magnitude.
    Higher score => more important => higher bit-width.
    """

    def __init__(self, model: nn.Module, layer_names: Sequence[str]):
        self.model = model
        self.layer_names = list(layer_names)
        self.scores = {n: 0.0 for n in self.layer_names}

    @torch.no_grad()
    def update_from_features(
        self,
        feats_fp: Dict[str, torch.Tensor],
        feats_q: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        for name in self.layer_names:
            if name not in feats_fp or name not in feats_q:
                continue
            a = feats_fp[name].float()
            b = feats_q[name].float()
            # relative MSE as quantization-induced distortion
            num = F.mse_loss(b, a, reduction="mean").item()
            den = a.pow(2).mean().item() + 1e-8
            score = num / den
            self.scores[name] = 0.9 * self.scores[name] + 0.1 * score
        return dict(self.scores)

    @torch.no_grad()
    def update_from_adjacent(self, feats: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Fallback: adjacent-layer representation change (no FP reference)."""
        names = [n for n in self.layer_names if n in feats]
        for i, name in enumerate(names):
            cur = feats[name].float()
            if i == 0:
                score = cur.var().item()
            else:
                prev = feats[names[i - 1]].float()
                # pool to same spatial size if needed
                if prev.shape[-2:] != cur.shape[-2:]:
                    prev = F.adaptive_avg_pool2d(prev, cur.shape[-2:])
                if prev.shape[1] != cur.shape[1]:
                    c = min(prev.shape[1], cur.shape[1])
                    prev = prev[:, :c]
                    cur_ = cur[:, :c]
                else:
                    cur_ = cur
                score = 1.0 - F.cosine_similarity(
                    prev.flatten(1), cur_.flatten(1), dim=1
                ).mean().item()
            self.scores[name] = 0.9 * self.scores[name] + 0.1 * float(score)
        return dict(self.scores)


def allocate_bits(
    scores: Dict[str, float],
    candidates: Sequence[int] = (4, 8),
    avg_budget: float = 5.0,
    param_counts: Dict[str, int] | None = None,
) -> Dict[str, int]:
    """
    Greedy bit allocation under average bit budget.
    Layers with higher sensitivity get higher precision.
    """
    if not scores:
        return {}
    names = list(scores.keys())
    param_counts = param_counts or {n: 1 for n in names}
    ranked = sorted(names, key=lambda n: scores[n], reverse=True)

    bits = {n: min(candidates) for n in names}
    total_params = float(sum(param_counts[n] for n in names))

    def avg_bit() -> float:
        return sum(bits[n] * param_counts[n] for n in names) / total_params

    # raise bits for sensitive layers while budget allows
    hi = max(candidates)
    for n in ranked:
        trial = dict(bits)
        trial[n] = hi
        trial_avg = sum(trial[k] * param_counts[k] for k in names) / total_params
        if trial_avg <= avg_budget + 1e-6:
            bits[n] = hi
        if avg_bit() >= avg_budget:
            break
    return bits


def map_stage_bits_to_modules(
    model: nn.Module,
    stage_bits: Dict[str, int],
    default_bit: int = 8,
) -> Dict[str, int]:
    """
    Expand stage-level bits (e.g., layer1/features.3) to leaf module names.
    Supports raw Conv2d/Linear and QuantConv2d/QuantLinear wrappers.

    For MobileNet-style `features.K` stages, assign each `features.i.*` module
    the bit of the next stage boundary (smallest K >= i), so inverted-residual
    blocks between hooks inherit a budgeted mix instead of default_bit.
    """
    from .fake_quant import QuantConv2d, QuantLinear

    bit_config: Dict[str, int] = {}
    stages = sorted(stage_bits.keys(), key=len, reverse=True)
    feature_stages: List[tuple[int, str]] = []
    for stage in stage_bits:
        if stage.startswith("features."):
            try:
                feature_stages.append((int(stage.split(".")[1]), stage))
            except (IndexError, ValueError):
                continue
    feature_stages.sort(key=lambda x: x[0])

    for name, module in model.named_modules():
        if isinstance(module, (QuantConv2d, QuantLinear)):
            pass
        elif isinstance(module, (nn.Conv2d, nn.Linear)):
            # skip inner modules owned by Quant wrappers
            if name.endswith(".conv") or name.endswith(".linear"):
                continue
        else:
            continue

        assigned = default_bit
        matched = False
        for stage in stages:
            if name == stage or name.startswith(stage + "."):
                assigned = stage_bits[stage]
                matched = True
                break
        if (not matched) and feature_stages and name.startswith("features."):
            parts = name.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                idx = int(parts[1])
                assigned = stage_bits[feature_stages[-1][1]]
                for sidx, sname in feature_stages:
                    if idx <= sidx:
                        assigned = stage_bits[sname]
                        break
        bit_config[name] = assigned
    return bit_config


def count_module_params(model: nn.Module, names: Sequence[str]) -> Dict[str, int]:
    name_to_module = dict(model.named_modules())
    out = {}
    for n in names:
        m = name_to_module[n]
        out[n] = sum(p.numel() for p in m.parameters())
    return out
