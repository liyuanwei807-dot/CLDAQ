"""Run related baselines: KD+W8 and SemCKD-style FD+W8."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEACHER = ROOT / "outputs" / "cifar100_resnet18" / "teacher.pth"
CFG = "configs/cifar100_resnet18.yaml"
LOG = ROOT / "outputs" / "related_baselines_chain.log"
SUMMARY = ROOT / "outputs" / "相关基线进度.md"

JOBS = [
    {
        "name": "kd_w8",
        "args": [
            "--ablation",
            "kd_w8",
            "--output_dir",
            "outputs/baseline_kd_w8",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "baseline_kd_w8" / "final_metrics.json",
    },
    {
        "name": "semckd_w8",
        "args": [
            "--ablation",
            "semckd_w8",
            "--output_dir",
            "outputs/baseline_semckd_w8",
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ],
        "metrics": ROOT / "outputs" / "baseline_semckd_w8" / "final_metrics.json",
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def write_summary() -> None:
    rows = [
        ("Ours CLDAQ (n=3)", "78.46±0.20", "5.01"),
        ("Uniform W8 (no KD)", "77.96", "8.0"),
        ("Uniform W4 (no KD)", "76.77", "4.0"),
        ("Student FP", "77.82", "32"),
    ]
    for job in JOBS:
        if job["metrics"].exists():
            m = json.loads(job["metrics"].read_text(encoding="utf-8"))
            rows.append((job["name"], f"{m.get('best_top1')}", f"{m.get('avg_weight_bit')}"))
        else:
            rows.append((job["name"], "RUNNING/PENDING", "8.0"))
    lines = [
        "# 相关基线进度（KD+W8 / SemCKD+W8）",
        "",
        "| Method | Top-1 (%) | Avg Bit |",
        "|--------|-----------|---------|",
    ]
    for name, top1, bit in rows:
        lines.append(f"| {name} | {top1} | {bit} |")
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
            log(f"SKIP {job['name']}")
            continue
        cmd = [py, "scripts/train.py", "--config", CFG, *job["args"]]
        log("RUN: " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(ROOT))
        codes.append(p.returncode)
        log(f"EXIT {p.returncode}: {job['name']}")
        write_summary()
        if p.returncode != 0:
            log(f"STOP: {job['name']}")
            break
    write_summary()
    ok = not codes or all(c == 0 for c in codes)
    log(f"Related baselines done. exit codes={codes}")
    if ok:
        log("CHAIN: starting MobileNetV2 phase")
        p2 = subprocess.run([py, "scripts/run_next_phase.py"], cwd=str(ROOT))
        log(f"EXIT next_phase={p2.returncode}")
        return p2.returncode
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
