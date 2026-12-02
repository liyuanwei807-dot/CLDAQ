"""Evaluate a saved student checkpoint: accuracy / size / latency / memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.models.backbones import build_model, default_feature_layers
from cldaq.quant.fake_quant import average_weight_bit, quantize_model
from cldaq.utils.data import build_dataloaders
from cldaq.utils.metrics import accuracy, measure_latency, model_size_mb, peak_memory_mb
from cldaq.utils.misc import AverageMeter, load_config, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cifar100_resnet18.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, num_classes = build_dataloaders(
        dataset=cfg["data"]["dataset"],
        data_root=str(ROOT / cfg["data"]["data_root"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
    )

    model = build_model(cfg["model"]["student"], num_classes=num_classes)
    if cfg["quant"].get("enable", True):
        quantize_model(model, default_bit=int(cfg["quant"].get("default_bit", 8)))

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["student"], strict=False)
    model.to(device).eval()

    top1 = AverageMeter()
    with torch.no_grad():
        for images, targets in test_loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            top1.update(accuracy(logits, targets)["top1"], images.size(0))

    sample, _ = next(iter(test_loader))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latency = measure_latency(model, sample[:1], device=device)
    metrics = {
        "top1": top1.avg,
        "model_size_mb": model_size_mb(model),
        "avg_weight_bit": average_weight_bit(model),
        "latency_ms": latency,
        "peak_cuda_mem_mb": peak_memory_mb(device),
        "feature_layers": default_feature_layers(cfg["model"]["student"]),
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
