"""
Strengthen experiments for submission readiness:
1) iso-bit no_adapt (static depth mix @ ~5-bit budget)
2) multi-seed Full CLDAQ (seeds 43, 44; seed 42 already done)

Usage:
  python scripts/run_strengthen.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEACHER = ROOT / "outputs" / "cifar100_resnet18" / "teacher.pth"
CFG = "configs/cifar100_resnet18.yaml"
LOG = ROOT / "outputs" / "strengthen_chain.log"
SUMMARY = ROOT / "outputs" / "加强实验进度.md"

JOBS = [
    # iso-bit adaptive ablation (do not overwrite old W8 no_adapt folder)
    {
        "name": "no_adapt_isobit",
        "args": [
            "--ablation",
            "no_adapt",
            "--output_dir",
            "outputs/ablation_no_adapt_isobit",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "ablation_no_adapt_isobit" / "final_metrics.json",
    },
    {
        "name": "full_seed43",
        "args": [
            "--ablation",
            "none",
            "--seed",
            "43",
            "--output_dir",
            "outputs/cifar100_resnet18_seed43",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "cifar100_resnet18_seed43" / "final_metrics.json",
    },
    {
        "name": "full_seed44",
        "args": [
            "--ablation",
            "none",
            "--seed",
            "44",
            "--output_dir",
            "outputs/cifar100_resnet18_seed44",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "cifar100_resnet18_seed44" / "final_metrics.json",
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def write_summary() -> None:
    rows = []
    base = ROOT / "outputs" / "cifar100_resnet18" / "final_metrics.json"
    if base.exists():
        m = json.loads(base.read_text(encoding="utf-8"))
        rows.append(("full seed42", m.get("best_top1"), m.get("avg_weight_bit")))
    old = ROOT / "outputs" / "ablation_no_adapt" / "final_metrics.json"
    if old.exists():
        m = json.loads(old.read_text(encoding="utf-8"))
        rows.append(("no_adapt_W8 (old)", m.get("best_top1"), m.get("avg_weight_bit")))
    for job in JOBS:
        if job["metrics"].exists():
            m = json.loads(job["metrics"].read_text(encoding="utf-8"))
            rows.append((job["name"], m.get("best_top1"), m.get("avg_weight_bit")))
        else:
            rows.append((job["name"], "RUNNING/PENDING", "-"))
    lines = [
        "# 加强实验进度（iso-bit 消融 + 多种子）",
        "",
        "| Run | Top-1 (%) | Avg Bit |",
        "|-----|-----------|---------|",
    ]
    for name, top1, bit in rows:
        lines.append(f"| {name} | {top1} | {bit} |")
    lines.append("")
    lines.append("旧 `no_adapt`（均匀 W8）保留作参考；投稿主消融用 `no_adapt_isobit`。")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote {SUMMARY}")


def main() -> int:
    if not TEACHER.exists():
        log(f"Missing teacher: {TEACHER}")
        return 1
    py = sys.executable
    codes: list[int] = []
    for job in JOBS:
        if job["metrics"].exists():
            log(f"SKIP {job['name']}, exists {job['metrics']}")
            continue
        cmd = [py, "scripts/train.py", "--config", CFG, *job["args"]]
        log("RUN: " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(ROOT))
        codes.append(p.returncode)
        log(f"EXIT {p.returncode}: {job['name']}")
        write_summary()
        if p.returncode != 0:
            log(f"STOP after failure: {job['name']}")
            break
    write_summary()
    log(f"All done. exit codes={codes}")
    if not codes:
        return 0
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
