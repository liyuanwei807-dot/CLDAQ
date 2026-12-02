"""
Phase after related baselines:
  1) MobileNetV2 student + ResNet-34 teacher (CLDAQ)
  Uses existing teacher checkpoint from ResNet experiments.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEACHER = ROOT / "outputs" / "cifar100_resnet18" / "teacher.pth"
LOG = ROOT / "outputs" / "next_phase_chain.log"
SUMMARY = ROOT / "outputs" / "下一阶段进度.md"

JOBS = [
    {
        "name": "mobilenetv2_cldaq",
        "args": [
            "--config",
            "configs/cifar100_mobilenetv2.yaml",
            "--ablation",
            "none",
            "--output_dir",
            "outputs/cifar100_mobilenetv2",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "cifar100_mobilenetv2" / "final_metrics.json",
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def write_summary() -> None:
    lines = ["# 下一阶段进度（MobileNetV2）", "", "| Run | Top-1 | Avg Bit | Status |", "|-----|-------|---------|--------|"]
    for job in JOBS:
        if job["metrics"].exists():
            m = json.loads(job["metrics"].read_text(encoding="utf-8"))
            lines.append(f"| {job['name']} | {m.get('best_top1')} | {m.get('avg_weight_bit')} | done |")
        else:
            lines.append(f"| {job['name']} | - | - | pending/running |")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if not TEACHER.exists():
        log(f"Missing teacher: {TEACHER}")
        return 1
    # wait until related baselines finished if still running markers absent
    py = sys.executable
    codes = []
    for job in JOBS:
        if job["metrics"].exists():
            log(f"SKIP {job['name']}")
            continue
        cmd = [py, "scripts/train.py", *job["args"]]
        log("RUN: " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(ROOT))
        codes.append(p.returncode)
        log(f"EXIT {p.returncode}: {job['name']}")
        write_summary()
        if p.returncode != 0:
            break
    write_summary()
    log(f"All done. exit codes={codes}")
    return 0 if (not codes or all(c == 0 for c in codes)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
