"""Download CIFAR-100 from multiple mirrors into torchvision-compatible path."""

from __future__ import annotations

import os
import ssl
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "cifar-100-python.tar.gz"
EXTRACT_DIR = DATA / "cifar-100-python"

URLS = [
    # HuggingFace mirror (often faster in CN)
    "https://hf-mirror.com/datasets/cifar100/resolve/main/data/cifar100.py",  # placeholder probe
    "https://hf-mirror.com/datasets/uoft-cs/cifar100/resolve/main/cifar-100-python.tar.gz",
    "https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar-100-python.tar.gz",
    "https://ossci-datasets.s3.amazonaws.com/cifar/cifar-100-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
]


def download(url: str, out: Path) -> int:
    print(f"TRY {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=90, context=ctx) as r, open(out, "wb") as f:
        total = r.headers.get("Content-Length")
        total_i = int(total) if total else None
        got = 0
        while True:
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if got // (2 * 1024 * 1024) != (got - len(chunk)) // (2 * 1024 * 1024):
                if total_i:
                    print(f"  {got / 1e6:.1f}/{total_i / 1e6:.1f} MB", flush=True)
                else:
                    print(f"  {got / 1e6:.1f} MB", flush=True)
    return out.stat().st_size


def is_valid_tar(path: Path) -> bool:
    try:
        with tarfile.open(path, "r:gz") as tar:
            names = tar.getnames()
            return any("train" in n for n in names) and any("test" in n for n in names)
    except Exception as exc:
        print(f"tar check failed: {exc}", flush=True)
        return False


def extract(path: Path) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as tar:
        tar.extractall(DATA)
    print(f"Extracted to {DATA}", flush=True)


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    # already extracted?
    if (EXTRACT_DIR / "train").exists() and (EXTRACT_DIR / "test").exists():
        print("CIFAR-100 already extracted.", flush=True)
        return 0

    urls = [u for u in URLS if u.endswith(".tar.gz")]
    for url in urls:
        try:
            if OUT.exists():
                OUT.unlink()
            size = download(url, OUT)
            print(f"SIZE {size}", flush=True)
            if size < 100_000_000:
                print("TOO SMALL, skip", flush=True)
                continue
            if not is_valid_tar(OUT):
                print("INVALID TAR, skip", flush=True)
                continue
            extract(OUT)
            print("DOWNLOAD OK", flush=True)
            return 0
        except Exception as exc:
            print(f"FAIL {type(exc).__name__}: {exc}", flush=True)
    print("ALL MIRRORS FAILED", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
