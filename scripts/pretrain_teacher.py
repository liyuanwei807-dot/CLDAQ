"""Pretrain a full-precision teacher before CLDAQ distillation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.models.backbones import build_model
from cldaq.utils.data import build_dataloaders
from cldaq.utils.metrics import accuracy
from cldaq.utils.misc import AverageMeter, load_config, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cifar100_resnet18.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / cfg["experiment"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, num_classes = build_dataloaders(
        dataset=cfg["data"]["dataset"],
        data_root=str(ROOT / cfg["data"]["data_root"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
    )
    teacher_name = cfg["model"]["teacher"]
    width = float(cfg["model"].get("teacher_width_mult", 1.0))
    model = build_model(teacher_name, num_classes=num_classes, width_mult=width).to(device)

    optim = SGD(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        momentum=0.9,
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    epochs = 2 if args.quick else args.epochs
    sched = CosineAnnealingLR(optim, T_max=epochs)
    best = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        loss_m, acc_m = AverageMeter(), AverageMeter()
        for images, targets in tqdm(train_loader, desc=f"Teacher {epoch}", leave=False):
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
                logits = model(images)
                val.update(accuracy(logits, targets)["top1"], images.size(0))
        print(f"[Teacher {epoch}/{epochs}] train={acc_m.avg:.2f} val={val.avg:.2f}")
        if val.avg > best:
            best = val.avg
            torch.save({"model": model.state_dict(), "acc": best, "name": teacher_name}, out_dir / "teacher.pth")
    print(f"Best teacher acc={best:.2f}, saved to {out_dir / 'teacher.pth'}")


if __name__ == "__main__":
    main()
