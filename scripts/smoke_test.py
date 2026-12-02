"""Offline smoke test without downloading CIFAR."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.distill.losses import CrossLayerFeatureLoss, infer_channels, total_loss
from cldaq.models.backbones import StudentTeacherPair, build_model, default_feature_layers
from cldaq.quant.fake_quant import apply_bit_config, average_weight_bit, quantize_model
from cldaq.quant.sensitivity import LayerSensitivityEstimator, allocate_bits, map_stage_bits_to_modules
from cldaq.utils.metrics import accuracy, measure_latency, model_size_mb


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    num_classes = 100
    student = build_model("resnet18", num_classes=num_classes)
    teacher = build_model("resnet34", num_classes=num_classes)
    s_layers = default_feature_layers("resnet18")
    t_layers = default_feature_layers("resnet34")

    quantize_model(student, default_bit=8)
    pair = StudentTeacherPair(student, teacher, s_layers, t_layers).to(device)

    # fake mini dataset
    x = torch.randn(64, 3, 32, 32)
    y = torch.randint(0, num_classes, (64,))
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)

    # init FD
    xb, yb = next(iter(loader))
    xb, yb = xb.to(device), yb.to(device)
    logits_s, logits_t, feats_s, feats_t = pair(xb)
    fd_module = CrossLayerFeatureLoss(
        infer_channels(feats_s, s_layers),
        infer_channels(feats_t, t_layers),
        s_layers,
        t_layers,
    ).to(device)

    sens = LayerSensitivityEstimator(pair.student, s_layers)
    optim = torch.optim.SGD(
        list(pair.student.parameters()) + list(fd_module.parameters()), lr=0.01, momentum=0.9
    )

    pair.student.train()
    for step, (images, targets) in enumerate(loader):
        images, targets = images.to(device), targets.to(device)
        logits_s, logits_t, feats_s, feats_t = pair(images)
        fd, _ = fd_module(feats_s, feats_t)
        loss, stats = total_loss(logits_s, logits_t, targets, fd)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sens.update_from_features(feats_t, feats_s)
        print(f"step={step} loss={stats['loss']:.4f} acc={accuracy(logits_s, targets)['top1']:.2f}")

    stage_bits = allocate_bits(sens.scores, candidates=[4, 8], avg_budget=5.0)
    bit_config = map_stage_bits_to_modules(pair.student, stage_bits, default_bit=8)
    apply_bit_config(pair.student, bit_config, act_bit=8)
    print("stage_bits:", stage_bits)
    print("avg_bit:", average_weight_bit(pair.student))
    print("size_mb:", round(model_size_mb(pair.student), 3))
    print("latency_ms:", round(measure_latency(pair.student, xb[:1], warmup=5, iters=20, device=device), 3))
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
