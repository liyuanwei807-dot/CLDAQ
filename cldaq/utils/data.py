from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


def _make_synthetic(num_train: int, num_test: int, num_classes: int = 100):
    """Local fallback when CIFAR cannot be downloaded."""
    g = torch.Generator().manual_seed(0)
    x_train = torch.randn(num_train, 3, 32, 32, generator=g)
    y_train = torch.randint(0, num_classes, (num_train,), generator=g)
    x_test = torch.randn(num_test, 3, 32, 32, generator=g)
    y_test = torch.randint(0, num_classes, (num_test,), generator=g)
    return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test), num_classes


def build_dataloaders(
    dataset: str = "cifar100",
    data_root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, int]:
    dataset = dataset.lower()
    if dataset in {"synthetic", "fake", "cifar100_synthetic"}:
        train_set, test_set, num_classes = _make_synthetic(2048, 512, 100)
    elif dataset == "cifar100":
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        test_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        cifar_dir = __import__("os").path.join(data_root, "cifar-100-python")
        already = __import__("os").path.exists(__import__("os").path.join(cifar_dir, "train"))
        try:
            train_set = datasets.CIFAR100(
                data_root, train=True, download=not already, transform=train_tf
            )
            test_set = datasets.CIFAR100(
                data_root, train=False, download=not already, transform=test_tf
            )
            num_classes = 100
        except Exception as exc:
            print(f"[WARN] CIFAR100 download/load failed: {exc}")
            print("[WARN] Falling back to synthetic dataset for pipeline validation.")
            train_set, test_set, num_classes = _make_synthetic(2048, 512, 100)
    elif dataset == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        test_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        train_set = datasets.CIFAR10(data_root, train=True, download=True, transform=train_tf)
        test_set = datasets.CIFAR10(data_root, train=False, download=True, transform=test_tf)
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, num_classes
