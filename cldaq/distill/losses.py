"""Distillation losses: logit KD + attention-based cross-layer feature matching."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    t = temperature
    log_p = F.log_softmax(student_logits / t, dim=1)
    q = F.softmax(teacher_logits / t, dim=1)
    return F.kl_div(log_p, q, reduction="batchmean") * (t * t)


class FeatureProjector(nn.Module):
    """1x1 conv / linear to align channel dims between teacher and student features."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
            x = self.proj(x)
            return x.flatten(1)
        return self.proj(x)


class CrossLayerFeatureLoss(nn.Module):
    """
    SemCKD-style cross-layer distillation:
    each student layer attends over multiple teacher layers.
    """

    def __init__(
        self,
        student_channels: Sequence[int],
        teacher_channels: Sequence[int],
        student_names: Sequence[str],
        teacher_names: Sequence[str],
    ):
        super().__init__()
        self.student_names = list(student_names)
        self.teacher_names = list(teacher_names)
        self.projectors = nn.ModuleDict()
        for s_name, s_c in zip(self.student_names, student_channels):
            for t_name, t_c in zip(self.teacher_names, teacher_channels):
                key = f"{s_name}__{t_name}".replace(".", "_")
                self.projectors[key] = FeatureProjector(s_c, t_c)
        # learnable attention logits: [Ns, Nt]
        self.attn_logits = nn.Parameter(
            torch.zeros(len(self.student_names), len(self.teacher_names))
        )

    def attention_weights(self) -> torch.Tensor:
        return F.softmax(self.attn_logits, dim=1)

    def forward(
        self,
        feats_s: Dict[str, torch.Tensor],
        feats_t: Dict[str, torch.Tensor],
        layer_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = self.attention_weights()  # [Ns, Nt]
        loss = feats_s[self.student_names[0]].new_tensor(0.0)
        for i, s_name in enumerate(self.student_names):
            fs = feats_s[s_name]
            layer_loss = fs.new_tensor(0.0)
            for j, t_name in enumerate(self.teacher_names):
                ft = feats_t[t_name].detach()
                key = f"{s_name}__{t_name}".replace(".", "_")
                fs_p = self.projectors[key](fs)
                if fs_p.shape[-2:] != ft.shape[-2:]:
                    fs_p = F.adaptive_avg_pool2d(fs_p, ft.shape[-2:])
                # normalize channels for stable matching
                fs_n = F.normalize(fs_p.flatten(2), dim=2)
                ft_n = F.normalize(ft.flatten(2), dim=2)
                pair = F.mse_loss(fs_n, ft_n)
                layer_loss = layer_loss + attn[i, j] * pair
            w = 1.0 if layer_weights is None else float(layer_weights[i])
            loss = loss + w * layer_loss
        loss = loss / len(self.student_names)
        return loss, attn.detach()


def infer_channels(feats: Dict[str, torch.Tensor], names: Sequence[str]) -> List[int]:
    chans = []
    for n in names:
        x = feats[n]
        chans.append(x.shape[1] if x.dim() >= 2 else x.shape[-1])
    return chans


def total_loss(
    logits_s: torch.Tensor,
    logits_t: torch.Tensor,
    targets: torch.Tensor,
    fd_loss: torch.Tensor,
    temperature: float = 4.0,
    lambda_ce: float = 1.0,
    lambda_kd: float = 1.0,
    lambda_fd: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ce = F.cross_entropy(logits_s, targets)
    kd = kd_loss(logits_s, logits_t, temperature=temperature)
    loss = lambda_ce * ce + lambda_kd * kd + lambda_fd * fd_loss
    stats = {
        "loss": float(loss.detach()),
        "ce": float(ce.detach()),
        "kd": float(kd.detach()),
        "fd": float(fd_loss.detach()),
    }
    return loss, stats
