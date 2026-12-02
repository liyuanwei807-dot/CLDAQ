"""Backbones with intermediate feature hooks for cross-layer distillation."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torchvision import models


class FeatureHook:
    """Collect named intermediate activations during forward."""

    def __init__(self, module: nn.Module, layer_names: Sequence[str]):
        self.features: Dict[str, torch.Tensor] = {}
        self.handles = []
        name_to_module = dict(module.named_modules())
        for name in layer_names:
            if name not in name_to_module:
                raise KeyError(f"Layer '{name}' not found in model.")
            handle = name_to_module[name].register_forward_hook(self._make_hook(name))
            self.handles.append(handle)

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            self.features[name] = out

        return hook

    def clear(self) -> None:
        self.features.clear()

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _cifar_resnet(arch: str, num_classes: int) -> nn.Module:
    builders = {
        "resnet18": models.resnet18,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
    }
    if arch not in builders:
        raise ValueError(f"Unsupported resnet arch: {arch}")
    net = builders[arch](weights=None, num_classes=num_classes)
    # CIFAR-friendly stem
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


def _mobilenet_v2(num_classes: int, width_mult: float = 1.0) -> nn.Module:
    net = models.mobilenet_v2(weights=None, num_classes=num_classes, width_mult=width_mult)
    # CIFAR-friendly stem: keep higher resolution on 32x32 inputs
    first = net.features[0][0]
    net.features[0][0] = nn.Conv2d(
        first.in_channels,
        first.out_channels,
        kernel_size=first.kernel_size,
        stride=1,
        padding=first.padding,
        bias=False,
    )
    return net


def default_feature_layers(arch: str) -> List[str]:
    if arch.startswith("resnet"):
        return ["layer1", "layer2", "layer3", "layer4"]
    if arch.startswith("mobilenet"):
        # representative stages in MobileNetV2 features
        return ["features.3", "features.6", "features.13", "features.17"]
    raise ValueError(f"No default feature layers for {arch}")


def build_model(
    name: str,
    num_classes: int = 100,
    width_mult: float = 1.0,
) -> nn.Module:
    name = name.lower()
    if name.startswith("resnet"):
        return _cifar_resnet(name, num_classes)
    if name in {"mobilenet_v2", "mobilenetv2"}:
        return _mobilenet_v2(num_classes, width_mult=width_mult)
    raise ValueError(f"Unsupported model: {name}")


def get_quantizable_layers(model: nn.Module) -> List[str]:
    """Return Conv2d / Linear module names for mixed-precision assignment."""
    names = []
    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)) and n:
            names.append(n)
    return names


class StudentTeacherPair(nn.Module):
    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        student_layers: Sequence[str],
        teacher_layers: Sequence[str],
    ):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.student_layers = list(student_layers)
        self.teacher_layers = list(teacher_layers)
        self.student_hook = FeatureHook(student, self.student_layers)
        self.teacher_hook = FeatureHook(teacher, self.teacher_layers)
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

    def forward(self, x: torch.Tensor):
        self.student_hook.clear()
        self.teacher_hook.clear()
        logits_s = self.student(x)
        with torch.no_grad():
            logits_t = self.teacher(x)
        feats_s = {k: v for k, v in self.student_hook.features.items()}
        feats_t = {k: v for k, v in self.teacher_hook.features.items()}
        return logits_s, logits_t, feats_s, feats_t
