"""
Train CLDAQ: Cross-Layer Feature Distillation + Adaptive Quantization.

Example:
  python scripts/train.py --config configs/cifar100_resnet18.yaml
  python scripts/train.py --config configs/cifar100_resnet18.yaml --quick  # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cldaq.distill.losses import CrossLayerFeatureLoss, infer_channels, total_loss
from cldaq.models.backbones import (
    StudentTeacherPair,
    build_model,
    default_feature_layers,
)
from cldaq.quant.fake_quant import apply_bit_config, average_weight_bit, quantize_model
from cldaq.quant.sensitivity import (
    LayerSensitivityEstimator,
    allocate_bits,
    count_module_params,
    map_stage_bits_to_modules,
)
from cldaq.utils.data import build_dataloaders
from cldaq.utils.metrics import accuracy, measure_latency, model_size_mb, peak_memory_mb
from cldaq.utils.misc import AverageMeter, load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/cifar100_resnet18.yaml")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--quick", action="store_true", help="1-2 epoch smoke test")
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help='Checkpoint path, or "auto" to load <output_dir>/best.pth',
    )
    p.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=[
            "none",
            "no_fd",
            "no_adapt",
            "no_feedback",
            "kd_w8",
            "semckd_w8",
            "fp",
            "uniform_w8",
        ],
        help="Ablation / related-baseline mode",
    )
    p.add_argument("--output_dir", type=str, default="", help="Override experiment.output_dir")
    p.add_argument(
        "--teacher_ckpt",
        type=str,
        default="",
        help="Teacher checkpoint path (default: <output_dir>/teacher.pth)",
    )
    p.add_argument("--epochs", type=int, default=0, help="Override train.epochs if >0")
    p.add_argument("--seed", type=int, default=-1, help="Override experiment.seed if >=0")
    return p.parse_args()


def apply_ablation(cfg: dict, ablation: str) -> dict:
    """Mutate cfg for ablation variants."""
    if ablation == "no_fd":
        cfg["distill"]["lambda_fd"] = 0.0
    elif ablation == "no_adapt":
        # iso-bit static mix under same avg budget; NOT sensitivity-driven; freeze after ep1
        cfg["quant"]["adaptive"] = False
        cfg["quant"]["static_budget_alloc"] = True
    elif ablation == "no_feedback":
        # allocate once at epoch 1 from sensitivity, never update again
        cfg["quant"]["adaptive"] = True
        cfg["distill"]["feedback_interval"] = 10**9
    elif ablation == "kd_w8":
        # related: logit KD + uniform W8 QAT (no FD, no mixed precision)
        cfg["distill"]["lambda_fd"] = 0.0
        cfg["quant"]["adaptive"] = False
        cfg["quant"]["static_budget_alloc"] = False
        cfg["quant"]["default_bit"] = 8
    elif ablation == "semckd_w8":
        # related: cross-layer FD (SemCKD-style) + uniform W8 QAT
        cfg["quant"]["adaptive"] = False
        cfg["quant"]["static_budget_alloc"] = False
        cfg["quant"]["default_bit"] = 8
    elif ablation == "fp":
        # FP student: CE only, no fake-quant
        cfg["quant"]["enable"] = False
        cfg["quant"]["adaptive"] = False
        cfg["distill"]["lambda_fd"] = 0.0
        cfg["distill"]["lambda_kd"] = 0.0
    elif ablation == "uniform_w8":
        # Uniform W8 QAT, CE only (no KD/FD)
        cfg["quant"]["enable"] = True
        cfg["quant"]["adaptive"] = False
        cfg["quant"]["static_budget_alloc"] = False
        cfg["quant"]["default_bit"] = 8
        cfg["distill"]["lambda_fd"] = 0.0
        cfg["distill"]["lambda_kd"] = 0.0
    else:
        cfg["quant"].setdefault("adaptive", True)
    cfg["experiment"]["ablation"] = ablation
    return cfg

def build_teacher_student(cfg, num_classes: int, device: torch.device):
    mcfg = cfg["model"]
    student_name = mcfg["student"]
    teacher_name = mcfg["teacher"]
    student = build_model(student_name, num_classes=num_classes)
    tw = float(mcfg.get("teacher_width_mult", 1.0))
    teacher = build_model(teacher_name, num_classes=num_classes, width_mult=tw)

    s_layers = default_feature_layers(student_name)
    t_layers = default_feature_layers(teacher_name)
    pair = StudentTeacherPair(student, teacher, s_layers, t_layers).to(device)
    return pair, s_layers, t_layers


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    top1 = AverageMeter()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        acc = accuracy(logits, targets, topk=(1,))["top1"]
        top1.update(acc, images.size(0))
    return top1.avg


def maybe_init_fd_module(pair, device):
    # one dry run to infer channels
    pair.train()
    dummy = torch.randn(2, 3, 32, 32, device=device)
    logits_s, logits_t, feats_s, feats_t = pair(dummy)
    s_ch = infer_channels(feats_s, pair.student_layers)
    t_ch = infer_channels(feats_t, pair.teacher_layers)
    fd = CrossLayerFeatureLoss(
        student_channels=s_ch,
        teacher_channels=t_ch,
        student_names=pair.student_layers,
        teacher_names=pair.teacher_layers,
    ).to(device)
    return fd


def reallocate_bits(cfg, pair, scores, s_layers):
    qcfg = cfg["quant"]
    stage_bits = allocate_bits(
        scores=scores,
        candidates=qcfg.get("bits_candidate", [4, 8]),
        avg_budget=float(qcfg.get("avg_bit_budget", 5.0)),
        param_counts=count_module_params(pair.student, s_layers),
    )
    bit_config = map_stage_bits_to_modules(
        pair.student,
        stage_bits,
        default_bit=int(qcfg.get("default_bit", 8)),
    )
    apply_bit_config(pair.student, bit_config, act_bit=8)
    return stage_bits, bit_config


def train_one_epoch(
    pair,
    fd_module,
    loader,
    optimizer,
    device,
    cfg,
    sensitivity: LayerSensitivityEstimator,
    epoch: int,
):
    pair.student.train()
    pair.teacher.eval()
    fd_module.train()
    meters = {k: AverageMeter() for k in ["loss", "ce", "kd", "fd", "acc"]}
    dcfg = cfg["distill"]

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits_s, logits_t, feats_s, feats_t = pair(images)
        fd, attn = fd_module(feats_s, feats_t)
        loss, stats = total_loss(
            logits_s,
            logits_t,
            targets,
            fd_loss=fd,
            temperature=float(dcfg["temperature"]),
            lambda_ce=float(dcfg["lambda_ce"]),
            lambda_kd=float(dcfg["lambda_kd"]),
            lambda_fd=float(dcfg["lambda_fd"]),
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # update sensitivity with teacher/student feature mismatch
        sensitivity.update_from_features(feats_t, feats_s)

        acc = accuracy(logits_s.detach(), targets, topk=(1,))["top1"]
        for k, v in stats.items():
            meters[k].update(v, images.size(0))
        meters["acc"].update(acc, images.size(0))
        pbar.set_postfix(loss=f"{meters['loss'].avg:.3f}", acc=f"{meters['acc'].avg:.2f}")

    return {k: m.avg for k, m in meters.items()}, sensitivity.scores


def main():
    args = parse_args()
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    cfg["quant"].setdefault("adaptive", True)
    cfg = apply_ablation(cfg, args.ablation)
    if args.seed >= 0:
        cfg["experiment"]["seed"] = int(args.seed)
    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = torch.device(
        args.device
        or cfg["eval"].get("device_override")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.output_dir:
        cfg["experiment"]["output_dir"] = args.output_dir
    out_dir = ROOT / cfg["experiment"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Ablation={args.ablation} output_dir={out_dir}")

    train_loader, test_loader, num_classes = build_dataloaders(
        dataset=cfg["data"]["dataset"],
        data_root=str(ROOT / cfg["data"]["data_root"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
    )
    cfg["model"]["num_classes"] = num_classes

    pair, s_layers, t_layers = build_teacher_student(cfg, num_classes, device)

    teacher_ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else (out_dir / "teacher.pth")
    if not teacher_ckpt.is_absolute():
        teacher_ckpt = ROOT / teacher_ckpt
    # fallback to main experiment teacher
    if not teacher_ckpt.exists():
        alt = ROOT / "outputs" / "cifar100_resnet18" / "teacher.pth"
        if alt.exists():
            teacher_ckpt = alt
    if teacher_ckpt.exists():
        state = torch.load(teacher_ckpt, map_location="cpu")
        missing, unexpected = pair.teacher.load_state_dict(state["model"], strict=False)
        print(f"Loaded teacher from {teacher_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        print(f"WARNING: {teacher_ckpt} not found. Teacher starts randomly initialized.")
        print("Run scripts/pretrain_teacher.py first for meaningful distillation.")

    # wrap student with fake-quant (uniform init, then adaptive reallocation)
    if cfg["quant"].get("enable", True):
        quantize_model(
            pair.student,
            bit_config=None,
            default_bit=int(cfg["quant"].get("default_bit", 8)),
            act_bit=8,
        )
        # rebuild hooks because modules were replaced
        pair = StudentTeacherPair(
            pair.student, pair.teacher, s_layers, t_layers
        ).to(device)

    fd_module = maybe_init_fd_module(pair, device)
    sensitivity = LayerSensitivityEstimator(pair.student, s_layers)

    params = list(pair.student.parameters()) + list(fd_module.parameters())
    optimizer = SGD(
        params,
        lr=float(cfg["train"]["lr"]),
        momentum=float(cfg["train"]["momentum"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    if args.quick:
        epochs = 2
    elif args.epochs > 0:
        epochs = args.epochs
    else:
        epochs = int(cfg["train"]["epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    history = []
    start_epoch = 1
    feedback_interval = int(cfg["distill"].get("feedback_interval", 5))
    adaptive = bool(cfg["quant"].get("adaptive", True))

    # resume from checkpoint (prefer last.pth, else best.pth / explicit path)
    resume_path = None
    if args.resume:
        if args.resume == "auto":
            last_p, best_p = out_dir / "last.pth", out_dir / "best.pth"
            resume_path = last_p if last_p.exists() else best_p
        else:
            resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = ROOT / resume_path
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu")
        missing_s, unexpected_s = pair.student.load_state_dict(ckpt["student"], strict=False)
        missing_f, unexpected_f = fd_module.load_state_dict(ckpt.get("fd_module", {}), strict=False)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_acc = float(ckpt.get("best_acc", 0.0))
        # best.pth may lag last; keep true best from best.pth if present
        best_p = out_dir / "best.pth"
        if best_p.exists() and resume_path.name != "best.pth":
            try:
                best_acc = max(best_acc, float(torch.load(best_p, map_location="cpu").get("best_acc", 0.0)))
            except Exception:
                pass
        bit_files = sorted(
            out_dir.glob("bit_config_ep*.json"),
            key=lambda p: int(p.stem.replace("bit_config_ep", "")),
        )
        if bit_files and cfg["quant"].get("enable", True):
            bit_data = json.loads(bit_files[-1].read_text(encoding="utf-8"))
            apply_bit_config(pair.student, bit_data.get("bit_config", {}), act_bit=8)
            print(f"Restored bit config from {bit_files[-1].name}")
        hist_path = out_dir / "history.json"
        if hist_path.exists():
            try:
                history = json.loads(hist_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                history = []
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(
            f"Resumed from {resume_path} -> next epoch {start_epoch}/{epochs}, "
            f"best_acc={best_acc:.2f} (student miss/unexp={len(missing_s)}/{len(unexpected_s)}, "
            f"fd miss/unexp={len(missing_f)}/{len(unexpected_f)})"
        )
        if start_epoch > epochs:
            print("Checkpoint already finished all epochs; writing final metrics from best.")
    elif args.resume:
        print(f"WARNING: resume requested but not found: {resume_path}")

    for epoch in range(start_epoch, epochs + 1):
        train_stats, scores = train_one_epoch(
            pair, fd_module, train_loader, optimizer, device, cfg, sensitivity, epoch
        )
        scheduler.step()

        # closed-loop bit reallocation
        stage_bits = {}
        do_realloc = (
            cfg["quant"].get("enable", True)
            and adaptive
            and (epoch == 1 or epoch % feedback_interval == 0 or epoch == epochs)
        )
        # no_feedback: sensitivity alloc only at epoch 1
        if args.ablation == "no_feedback":
            do_realloc = cfg["quant"].get("enable", True) and epoch == 1
        # no_adapt: iso-bit static (depth prior), ignore sensitivity, only epoch 1
        static_alloc = bool(cfg["quant"].get("static_budget_alloc", False))
        if static_alloc:
            do_realloc = cfg["quant"].get("enable", True) and epoch == 1
        if do_realloc:
            alloc_scores = scores
            if static_alloc:
                # deeper stages get lower priority; no teacher-student sensitivity
                alloc_scores = {
                    n: float(len(s_layers) - i) for i, n in enumerate(s_layers)
                }
            stage_bits, bit_config = reallocate_bits(cfg, pair, alloc_scores, s_layers)
            with open(out_dir / f"bit_config_ep{epoch}.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "stage_bits": stage_bits,
                        "bit_config": bit_config,
                        "alloc_mode": "static_depth" if static_alloc else "sensitivity",
                    },
                    f,
                    indent=2,
                )
        val_acc = evaluate(pair.student, test_loader, device)
        avg_bit = average_weight_bit(pair.student) if cfg["quant"].get("enable", True) else 32.0
        record = {
            "epoch": epoch,
            **train_stats,
            "val_top1": val_acc,
            "avg_weight_bit": avg_bit,
            "lr": optimizer.param_groups[0]["lr"],
            "stage_bits": stage_bits,
        }
        history.append(record)
        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(
            f"[{epoch}/{epochs}] train_acc={train_stats['acc']:.2f} "
            f"val_acc={val_acc:.2f} avg_bit={avg_bit:.2f}"
        )

        torch.save(
            {
                "student": pair.student.state_dict(),
                "fd_module": fd_module.state_dict(),
                "epoch": epoch,
                "best_acc": best_acc,
                "cfg": cfg,
            },
            out_dir / "last.pth",
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "student": pair.student.state_dict(),
                    "fd_module": fd_module.state_dict(),
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "cfg": cfg,
                },
                out_dir / "best.pth",
            )

    # final efficiency metrics
    sample, _ = next(iter(test_loader))
    sample = sample[:1]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latency = None
    if cfg["eval"].get("measure_latency", True):
        latency = measure_latency(
            pair.student,
            sample,
            warmup=int(cfg["eval"].get("latency_warmup", 50)),
            iters=int(cfg["eval"].get("latency_iters", 200)),
            device=device,
        )
    metrics = {
        "best_top1": best_acc,
        "model_size_mb": model_size_mb(pair.student),
        "avg_weight_bit": average_weight_bit(pair.student) if cfg["quant"].get("enable", True) else 32.0,
        "latency_ms": latency,
        "peak_cuda_mem_mb": peak_memory_mb(device),
        "device": str(device),
        "ablation": args.ablation,
    }
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Final metrics:", json.dumps(metrics, indent=2))
    print(f"Artifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()
