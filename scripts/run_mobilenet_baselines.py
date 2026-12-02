"""MobileNetV2 FP + Uniform W8 controls for transfer table."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEACHER = ROOT / "outputs" / "cifar100_resnet18" / "teacher.pth"
CFG = "configs/cifar100_mobilenetv2.yaml"
LOG = ROOT / "outputs" / "mobilenet_baselines_chain.log"
SUMMARY = ROOT / "outputs" / "mobilenet_baselines_progress.md"

JOBS = [
    {
        "name": "mobilenet_fp",
        "args": [
            "--config",
            CFG,
            "--ablation",
            "fp",
            "--output_dir",
            "outputs/cifar100_mobilenetv2_fp",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "cifar100_mobilenetv2_fp" / "final_metrics.json",
    },
    {
        "name": "mobilenet_uniform_w8",
        "args": [
            "--config",
            CFG,
            "--ablation",
            "uniform_w8",
            "--output_dir",
            "outputs/cifar100_mobilenetv2_uniform_w8",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "cifar100_mobilenetv2_uniform_w8" / "final_metrics.json",
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def write_summary() -> None:
    rows = [
        ("CLDAQ MobileNetV2 (fixed)", "69.11", "5.13"),
    ]
    for job in JOBS:
        if job["metrics"].exists():
            m = json.loads(job["metrics"].read_text(encoding="utf-8"))
            rows.append(
                (
                    job["name"],
                    f"{m.get('best_top1')}",
                    f"{m.get('avg_weight_bit')}",
                )
            )
        else:
            bit = "32" if "fp" in job["name"] else "8.0"
            rows.append((job["name"], "RUNNING/PENDING", bit))
    lines = [
        "# MobileNetV2 对照进度（FP / Uniform W8）",
        "",
        "| Method | Top-1 (%) | Avg Bit |",
        "|--------|-----------|---------|",
    ]
    for name, top1, bit in rows:
        lines.append(f"| {name} | {top1} | {bit} |")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote {SUMMARY}")


def main() -> int:
    LOG.write_text("MobileNet baselines start\n", encoding="utf-8")
    write_summary()
    codes = []
    for job in JOBS:
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), *job["args"]]
        log("RUN: " + " ".join(cmd))
        codes.append(subprocess.call(cmd, cwd=str(ROOT)))
        write_summary()
        if codes[-1] != 0:
            log(f"FAILED {job['name']} code={codes[-1]}")
            return codes[-1]
    log(f"MobileNet baselines done. exit codes={codes}")
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
