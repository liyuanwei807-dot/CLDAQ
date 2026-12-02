"""Uniform-bit QAT baseline (no distillation, no adaptive bits)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.models.backbones import build_model
from cldaq.quant.fake_quant import average_weight_bit, quantize_model
from cldaq.utils.data import build_dataloaders
from cldaq.utils.metrics import accuracy, measure_latency, model_size_mb, peak_memory_mb
from cldaq.utils.misc import AverageMeter, load_config, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar100_resnet18.yaml")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--bit", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "outputs" / f"cifar100_resnet18_uniform_w{args.bit}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, num_classes = build_dataloaders(
        dataset=cfg["data"]["dataset"],
        data_root=str(ROOT / cfg["data"]["data_root"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
    )
    model = build_model(cfg["model"]["student"], num_classes=num_classes)
    quantize_model(model, default_bit=args.bit, act_bit=8)
    model.to(device)

    optim = SGD(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        momentum=0.9,
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    epochs = 2 if args.quick else args.epochs
    sched = CosineAnnealingLR(optim, T_max=epochs)
    best = 0.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_m, acc_m = AverageMeter(), AverageMeter()
        for images, targets in tqdm(train_loader, desc=f"UQ{args.bit} {epoch}", leave=False):
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, targets)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            loss_m.update(loss.item(), images.size(0))
            acc_m.update(accuracy(logits, targets)["top1"], images.size(0))
        sched.step()

        model.eval()
        val = AverageMeter()
        with torch.no_grad():
            for images, targets in test_loader:
                images, targets = images.to(device), targets.to(device)
                val.update(accuracy(model(images), targets)["top1"], images.size(0))
        print(f"[UQ{args.bit} {epoch}/{epochs}] train={acc_m.avg:.2f} val={val.avg:.2f}")
        history.append({"epoch": epoch, "train": acc_m.avg, "val": val.avg})
        if val.avg > best:
            best = val.avg
            torch.save({"model": model.state_dict(), "acc": best, "bit": args.bit}, out_dir / "best.pth")

    sample, _ = next(iter(test_loader))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    metrics = {
        "best_top1": best,
        "avg_weight_bit": average_weight_bit(model),
        "model_size_mb": model_size_mb(model),
        "latency_ms": measure_latency(model, sample[:1], device=device),
        "peak_cuda_mem_mb": peak_memory_mb(device),
        "bit": args.bit,
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Uniform QAT metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
