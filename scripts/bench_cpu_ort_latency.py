"""
CPU / ONNX Runtime latency for edge-oriented metrics.

Measures:
  - PyTorch CPU (1-thread and 4-thread)
  - ONNX Runtime CPU (FP32 export)

FakeQuant checkpoints are timed in PyTorch as simulation; ORT uses an FP32
export of the same architecture with loaded weights (fake-quant modules folded
to float forward). This is honest for systems tables: true INT kernels need
vendor backends.

Example:
  python scripts/bench_cpu_ort_latency.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.models.backbones import build_model
from cldaq.quant.fake_quant import QuantConv2d, QuantLinear, quantize_model
from cldaq.utils.misc import load_config


def fold_fakequant_to_float(model: nn.Module) -> nn.Module:
    """Replace Quant* wrappers with plain Conv/Linear keeping float weights."""
    for name, module in list(model.named_children()):
        if isinstance(module, QuantConv2d):
            conv = nn.Conv2d(
                module.conv.in_channels,
                module.conv.out_channels,
                kernel_size=module.conv.kernel_size,
                stride=module.conv.stride,
                padding=module.conv.padding,
                dilation=module.conv.dilation,
                groups=module.conv.groups,
                bias=module.conv.bias is not None,
            )
            conv.weight.data.copy_(module.conv.weight.data)
            if module.conv.bias is not None:
                conv.bias.data.copy_(module.conv.bias.data)
            setattr(model, name, conv)
        elif isinstance(module, QuantLinear):
            lin = nn.Linear(
                module.linear.in_features,
                module.linear.out_features,
                bias=module.linear.bias is not None,
            )
            lin.weight.data.copy_(module.linear.weight.data)
            if module.linear.bias is not None:
                lin.bias.data.copy_(module.linear.bias.data)
            setattr(model, name, lin)
        else:
            fold_fakequant_to_float(module)
    return model


@torch.no_grad()
def torch_cpu_latency(model: nn.Module, x: torch.Tensor, warmup: int, iters: int, threads: int) -> float:
    torch.set_num_threads(threads)
    model.eval().cpu()
    x = x.cpu()
    for _ in range(warmup):
        _ = model(x)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / iters


def ort_cpu_latency(onnx_path: Path, warmup: int, iters: int) -> float:
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    if len(shape) != 4:
        shape = [1, 3, 32, 32]
    data = np.random.randn(*shape).astype(np.float32)
    feed = {inp.name: data}
    for _ in range(warmup):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, feed)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / iters


def load_student(cfg, ckpt_path: Path, quantized: bool) -> nn.Module:
    model = build_model(cfg["model"]["student"], num_classes=int(cfg["model"].get("num_classes", 100)))
    if quantized:
        quantize_model(model, default_bit=int(cfg["quant"].get("default_bit", 8)))
    ckpt = torch.load(ckpt_path, map_location="cpu")
    key = "student" if "student" in ckpt else "model"
    model.load_state_dict(ckpt[key], strict=False)
    return model


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/cifar100_resnet18.yaml")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument(
        "--out",
        default="outputs/cpu_ort_latency.json",
        help="JSON output path under code/",
    )
    args = p.parse_args()

    cfg = load_config(ROOT / args.config)
    cfg["model"]["num_classes"] = 100
    x = torch.randn(1, 3, 32, 32)

    jobs = [
        ("FP_student", ROOT / "outputs/cifar100_resnet18_fp_baseline/best.pth", False),
        ("Ours_CLDAQ", ROOT / "outputs/cifar100_resnet18/best.pth", True),
        ("Uniform_W8", ROOT / "outputs/cifar100_resnet18_uniform_w8/best.pth", True),
        ("Uniform_W4", ROOT / "outputs/cifar100_resnet18_uniform_w4/best.pth", True),
    ]

    results = []
    onnx_dir = ROOT / "outputs" / "onnx_export"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    for name, ckpt, quant in jobs:
        if not ckpt.exists():
            results.append({"name": name, "error": f"missing {ckpt}"})
            continue
        print(f"== {name} ==")
        model = load_student(cfg, ckpt, quantized=quant)
        row = {"name": name, "ckpt": str(ckpt), "quantized_train": quant}

        row["torch_cpu_1thread_ms"] = torch_cpu_latency(model, x, args.warmup, args.iters, threads=1)
        row["torch_cpu_4thread_ms"] = torch_cpu_latency(model, x, args.warmup, args.iters, threads=4)
        print(f"  torch CPU 1/4 thr: {row['torch_cpu_1thread_ms']:.3f} / {row['torch_cpu_4thread_ms']:.3f} ms")

        # ORT: fold fakequant to float weights then export
        export_model = fold_fakequant_to_float(model) if quant else model
        export_model.eval().cpu()
        onnx_path = onnx_dir / f"{name}.onnx"
        torch.onnx.export(
            export_model,
            x.cpu(),
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        row["ort_cpu_ms"] = ort_cpu_latency(onnx_path, args.warmup, args.iters)
        row["onnx_path"] = str(onnx_path)
        print(f"  ORT CPU: {row['ort_cpu_ms']:.3f} ms")
        results.append(row)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"warmup": args.warmup, "iters": args.iters, "input": [1, 3, 32, 32], "results": results}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # markdown table
    md = ROOT / "outputs" / "边缘CPU延迟.md"
    lines = [
        "# 边缘向 CPU / ORT 延迟（CIFAR 32×32, batch=1）",
        "",
        "| Model | Torch CPU 1-thr (ms) | Torch CPU 4-thr (ms) | ORT CPU (ms) |",
        "|-------|----------------------|----------------------|--------------|",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['name']} | ERR | ERR | ERR |")
        else:
            lines.append(
                f"| {r['name']} | {r['torch_cpu_1thread_ms']:.3f} | {r['torch_cpu_4thread_ms']:.3f} | {r['ort_cpu_ms']:.3f} |"
            )
    lines += [
        "",
        "说明：ORT 导出为 FP32 权重前向（FakeQuant 已折叠）；非厂商 INT4/INT8 内核。",
        f"原始 JSON：`{out_path.relative_to(ROOT)}`",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Wrote {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
