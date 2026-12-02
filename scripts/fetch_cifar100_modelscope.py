"""Try ModelScope / alternate sources for CIFAR-100."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = DATA / "cifar-100-python"


def export_from_arrays(train_x, train_y, test_x, test_y) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def dump(name, x, y):
        # x: NHWC uint8 or NCHW
        x = np.asarray(x)
        if x.ndim == 4 and x.shape[-1] == 3:
            chw = np.transpose(x, (0, 3, 1, 2)).reshape(len(x), -1)
        elif x.ndim == 4 and x.shape[1] == 3:
            chw = x.reshape(len(x), -1)
        else:
            raise ValueError(f"Unexpected image shape: {x.shape}")
        obj = {
            "data": chw.astype(np.uint8),
            "fine_labels": [int(v) for v in y],
            "coarse_labels": [int(v) // 5 for v in y],
            "batch_label": name,
            "filenames": [f"{name}_{i}.png" for i in range(len(y))],
        }
        with open(OUT_DIR / name, "wb") as f:
            pickle.dump(obj, f, protocol=2)
        print(f"Wrote {OUT_DIR / name} {chw.shape}", flush=True)

    dump("train", train_x, train_y)
    dump("test", test_x, test_y)
    meta = {
        "fine_label_names": [f"class_{i}" for i in range(100)],
        "coarse_label_names": [f"super_{i}" for i in range(20)],
    }
    with open(OUT_DIR / "meta", "wb") as f:
        pickle.dump(meta, f, protocol=2)
    print("DONE", OUT_DIR, flush=True)


def try_modelscope() -> bool:
    try:
        from modelscope.msdatasets import MsDataset

        print("Trying ModelScope cifar100...", flush=True)
        # common ids vary; try a few
        for name in ["cifar100", "CIFAR100", "AI-ModelScope/cifar100"]:
            try:
                ds = MsDataset.load(name)
                print("loaded", name, ds, flush=True)
                # convert depending on structure
                train = ds["train"] if isinstance(ds, dict) else ds
                print(type(train), flush=True)
                return False  # inspected manually if needed
            except Exception as e:
                print(f"MsDataset {name} failed: {e}", flush=True)
        return False
    except Exception as e:
        print("modelscope unavailable:", e, flush=True)
        return False


def try_torchvision_direct_urls() -> bool:
    import ssl
    import tarfile
    import urllib.request

    urls = [
        # community mirrors / cached copies
        "https://github.com/yoongi0428/cifar100/releases/download/v1.0/cifar-100-python.tar.gz",
        "https://figshare.com/ndownloader/files/38030865",
        "https://data.deepai.org/cifar100.zip",
        "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
    ]
    tar_path = DATA / "cifar-100-python.tar.gz"
    DATA.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context()

    for url in urls:
        try:
            print("TRY", url, flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60, context=ctx) as r, open(tar_path, "wb") as f:
                got = 0
                while True:
                    chunk = r.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if got % (5 * 1024 * 1024) < 256 * 1024:
                        print(f"  {got/1e6:.1f} MB", flush=True)
            size = tar_path.stat().st_size
            print("SIZE", size, flush=True)
            if size < 50_000_000:
                continue
            # may be zip or tar.gz
            if tarfile.is_tarfile(tar_path):
                with tarfile.open(tar_path, "r:*") as tar:
                    tar.extractall(DATA)
                if (OUT_DIR / "train").exists():
                    print("EXTRACT OK", flush=True)
                    return True
            else:
                import zipfile

                if zipfile.is_zipfile(tar_path):
                    with zipfile.ZipFile(tar_path) as zf:
                        zf.extractall(DATA)
                    if (OUT_DIR / "train").exists():
                        print("ZIP EXTRACT OK", flush=True)
                        return True
        except Exception as e:
            print("FAIL", type(e).__name__, e, flush=True)
    return False


def main() -> int:
    if (OUT_DIR / "train").exists() and (OUT_DIR / "test").exists():
        print("Already present", flush=True)
        return 0
    if try_torchvision_direct_urls():
        return 0
    try_modelscope()
    print("FAILED", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
