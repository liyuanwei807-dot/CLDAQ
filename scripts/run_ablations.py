"""Run CLDAQ ablations sequentially and summarize results."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEACHER = ROOT / "outputs" / "cifar100_resnet18" / "teacher.pth"
CFG = "configs/cifar100_resnet18.yaml"
LOG = ROOT / "outputs" / "ablation_chain.log"

ABLATIONS = [
    ("no_fd", "outputs/ablation_no_fd"),
    ("no_adapt", "outputs/ablation_no_adapt"),
    ("no_feedback", "outputs/ablation_no_feedback"),
]


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main() -> int:
    if not TEACHER.exists():
        log(f"Missing teacher: {TEACHER}")
        return 1
    py = sys.executable
    codes = []
    for name, out_dir in ABLATIONS:
        metrics = ROOT / out_dir / "final_metrics.json"
        if metrics.exists():
            log(f"SKIP {name}, exists {metrics}")
            continue
        cmd = [
            py,
            "scripts/train.py",
            "--config",
            CFG,
            "--ablation",
            name,
            "--output_dir",
            out_dir,
            "--teacher_ckpt",
            str(TEACHER),
            "--resume",
            "auto",
        ]
        log("RUN: " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(ROOT))
        codes.append(p.returncode)
        log(f"EXIT {p.returncode}: {name}")
        if p.returncode != 0:
            log(f"STOP chain after failure: {name}")
            break

    # summary table
    rows = []
    full = ROOT / "outputs" / "cifar100_resnet18" / "final_metrics.json"
    if full.exists():
        m = json.loads(full.read_text(encoding="utf-8"))
        rows.append(("full (Ours)", m.get("best_top1"), m.get("avg_weight_bit")))
    for name, out_dir in ABLATIONS:
        mp = ROOT / out_dir / "final_metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            rows.append((name, m.get("best_top1"), m.get("avg_weight_bit")))
    summary = ROOT / "outputs" / "消融结果.md"
    lines = [
        "# 消融实验结果",
        "",
        "| Variant | Top-1 (%) | Avg Bit |",
        "|---------|-----------|---------|",
    ]
    for name, top1, bit in rows:
        lines.append(f"| {name} | {top1} | {bit} |")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote {summary}")
    log(f"All done. exit codes={codes}")
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
