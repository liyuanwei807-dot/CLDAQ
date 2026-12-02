"""Lightweight fake-quant modules for QAT / mixed-precision."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


class FakeQuantize(nn.Module):
    def __init__(self, bit: int = 8, symmetric: bool = True, ema_decay: float = 0.9):
        super().__init__()
        self.bit = int(bit)
        self.symmetric = symmetric
        self.ema_decay = ema_decay
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    def set_bit(self, bit: int) -> None:
        self.bit = int(bit)

    def _update_range(self, x: torch.Tensor) -> None:
        x_min = x.detach().amin()
        x_max = x.detach().amax()
        if self.initialized.item() == 0:
            self.min_val.copy_(x_min)
            self.max_val.copy_(x_max)
            self.initialized.fill_(1)
        else:
            self.min_val.mul_(self.ema_decay).add_(x_min * (1 - self.ema_decay))
            self.max_val.mul_(self.ema_decay).add_(x_max * (1 - self.ema_decay))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bit >= 32:
            return x
        if self.training:
            self._update_range(x)

        qmin, qmax = 0, 2**self.bit - 1
        if self.symmetric:
            max_abs = torch.maximum(self.min_val.abs(), self.max_val.abs()).clamp(min=1e-8)
            scale = max_abs / (2 ** (self.bit - 1) - 1)
            zero_point = 0.0
            x_int = ste_round(x / scale).clamp(-(2 ** (self.bit - 1)), 2 ** (self.bit - 1) - 1)
            return x_int * scale
        else:
            scale = ((self.max_val - self.min_val) / float(qmax - qmin)).clamp(min=1e-8)
            zero_point = ste_round(qmin - self.min_val / scale).clamp(qmin, qmax)
            x_int = ste_round(x / scale + zero_point).clamp(qmin, qmax)
            return (x_int - zero_point) * scale


class QuantConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, weight_bit: int = 8, act_bit: int = 8):
        super().__init__()
        self.conv = conv
        self.weight_fake = FakeQuantize(bit=weight_bit)
        self.act_fake = FakeQuantize(bit=act_bit, symmetric=False)

    def set_bits(self, weight_bit: Optional[int] = None, act_bit: Optional[int] = None) -> None:
        if weight_bit is not None:
            self.weight_fake.set_bit(weight_bit)
        if act_bit is not None:
            self.act_fake.set_bit(act_bit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.act_fake(x)
        w_q = self.weight_fake(self.conv.weight)
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, weight_bit: int = 8, act_bit: int = 8):
        super().__init__()
        self.linear = linear
        self.weight_fake = FakeQuantize(bit=weight_bit)
        self.act_fake = FakeQuantize(bit=act_bit, symmetric=False)

    def set_bits(self, weight_bit: Optional[int] = None, act_bit: Optional[int] = None) -> None:
        if weight_bit is not None:
            self.weight_fake.set_bit(weight_bit)
        if act_bit is not None:
            self.act_fake.set_bit(act_bit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.act_fake(x)
        w_q = self.weight_fake(self.linear.weight)
        return F.linear(x_q, w_q, self.linear.bias)


def _replace_module(root: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parts = module_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def quantize_model(
    model: nn.Module,
    bit_config: Optional[Dict[str, int]] = None,
    default_bit: int = 8,
    act_bit: int = 8,
) -> nn.Module:
    """
    Replace Conv2d/Linear with fake-quant wrappers.
    bit_config: mapping of module name -> weight bit-width.
    """
    bit_config = bit_config or {}
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and name:
            targets.append((name, "conv"))
        elif isinstance(module, nn.Linear) and name:
            targets.append((name, "linear"))

    for name, kind in targets:
        wbit = int(bit_config.get(name, default_bit))
        # fetch current module each time after previous replacements
        cur = dict(model.named_modules())[name]
        if kind == "conv" and isinstance(cur, nn.Conv2d):
            _replace_module(model, name, QuantConv2d(cur, weight_bit=wbit, act_bit=act_bit))
        elif kind == "linear" and isinstance(cur, nn.Linear):
            _replace_module(model, name, QuantLinear(cur, weight_bit=wbit, act_bit=act_bit))
    return model


def apply_bit_config(model: nn.Module, bit_config: Dict[str, int], act_bit: int = 8) -> None:
    for name, module in model.named_modules():
        if isinstance(module, (QuantConv2d, QuantLinear)):
            wbit = int(bit_config.get(name, module.weight_fake.bit))
            module.set_bits(weight_bit=wbit, act_bit=act_bit)


def average_weight_bit(model: nn.Module) -> float:
    total_params = 0
    total_bits = 0
    for module in model.modules():
        if isinstance(module, QuantConv2d):
            n = module.conv.weight.numel()
            total_params += n
            total_bits += n * module.weight_fake.bit
        elif isinstance(module, QuantLinear):
            n = module.linear.weight.numel()
            total_params += n
            total_bits += n * module.weight_fake.bit
    if total_params == 0:
        return 32.0
    return total_bits / total_params
