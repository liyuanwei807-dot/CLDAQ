"""Fetch CIFAR-100 via HuggingFace mirror and export torchvision-compatible files."""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = DATA / "cifar-100-python"


def main() -> int:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # avoid permission quirks on locked incomplete archives
    DATA.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    import numpy as np

    print("Loading cifar100 from HF mirror...", flush=True)
    ds = load_dataset("cifar100", cache_dir=str(DATA / "hf_cache"))
    print(ds, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def dump_split(split_name: str, out_name: str):
        split = ds[split_name]
        # HF cifar100 fields: img, fine_label, coarse_label
        data = []
        fine = []
        coarse = []
        for row in split:
            img = np.array(row["img"], dtype=np.uint8)  # HWC
            # torchvision CIFAR stores CHW flattened? Actually HWC in row-major then reshape
            # Official format: 3072 uint8 array in CHW order
            chw = np.transpose(img, (2, 0, 1)).reshape(-1)
            data.append(chw)
            fine.append(int(row["fine_label"]))
            coarse.append(int(row["coarse_label"]))
        arr = np.vstack(data)  # N x 3072
        obj = {
            "data": arr.astype(np.uint8),
            "fine_labels": fine,
            "coarse_labels": coarse,
            "batch_label": out_name,
            "filenames": [f"{out_name}_{i}.png" for i in range(len(fine))],
        }
        path = OUT_DIR / out_name
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=2)
        print(f"Wrote {path} shape={arr.shape}", flush=True)

    dump_split("train", "train")
    dump_split("test", "test")

    meta = {
        "fine_label_names": [f"class_{i}" for i in range(100)],
        "coarse_label_names": [f"super_{i}" for i in range(20)],
    }
    with open(OUT_DIR / "meta", "wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"CIFAR-100 ready at {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
