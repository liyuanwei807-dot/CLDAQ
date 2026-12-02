"""
ORT CPU INT8 latency (dynamic + static quantization).

Uses existing FP32 ONNX exports (or re-exports from checkpoints), then:
  - dynamic weight INT8
  - static INT8 with CIFAR-100 calibration (preferred for CNNs)

This is real integer execution on ORT CPUExecutionProvider — not FakeQuant
simulation, and not vendor GPU/NPU TensorRT kernels.

Example:
  python scripts/bench_ort_int8_latency.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.models.backbones import build_model
from cldaq.quant.fake_quant import QuantConv2d, QuantLinear, quantize_model
from cldaq.utils.misc import load_config
from scripts.bench_cpu_ort_latency import fold_fakequant_to_float, load_student


def ort_latency(onnx_path: Path, warmup: int, iters: int) -> float:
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
    return (time.perf_counter() - t0) * 1000.0 / iters


class CifarCalibReader:
    """Minimal calibration reader for ORT static quantization."""

    def __init__(self, data_root: Path, input_name: str, max_batches: int = 32, batch_size: int = 8):
        from torchvision import datasets, transforms

        tfm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ]
        )
        ds = datasets.CIFAR100(str(data_root), train=True, download=False, transform=tfm)
        self.loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
        self.input_name = input_name
        self.max_batches = max_batches
        self._iter = None
        self._count = 0

    def get_next(self):
        if self._iter is None:
            self._iter = iter(self.loader)
            self._count = 0
        if self._count >= self.max_batches:
            return None
        try:
            images, _ = next(self._iter)
        except StopIteration:
            return None
        self._count += 1
        return {self.input_name: images.numpy().astype(np.float32)}


def ensure_fp32_onnx(name: str, ckpt: Path, quant: bool, cfg, onnx_dir: Path) -> Path | None:
    onnx_path = onnx_dir / f"{name}.onnx"
    if onnx_path.exists():
        return onnx_path
    if not ckpt.exists():
        return None
    model = load_student(cfg, ckpt, quantized=quant)
    export_model = fold_fakequant_to_float(model) if quant else model
    export_model.eval().cpu()
    x = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        export_model,
        x,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    return onnx_path


def main() -> int:
    from onnxruntime.quantization import QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/cifar100_resnet18.yaml")
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--calib_batches", type=int, default=40)
    args = p.parse_args()

    cfg = load_config(ROOT / args.config)
    cfg["model"]["num_classes"] = 100
    onnx_dir = ROOT / "outputs" / "onnx_export"
    int8_dir = ROOT / "outputs" / "onnx_int8"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("FP_student", ROOT / "outputs/cifar100_resnet18_fp_baseline/best.pth", False),
        ("Ours_CLDAQ", ROOT / "outputs/cifar100_resnet18/best.pth", True),
        ("Uniform_W8", ROOT / "outputs/cifar100_resnet18_uniform_w8/best.pth", True),
        ("Uniform_W4", ROOT / "outputs/cifar100_resnet18_uniform_w4/best.pth", True),
    ]

    results = []
    for name, ckpt, quant in jobs:
        print(f"== {name} ==")
        fp32 = ensure_fp32_onnx(name, ckpt, quant, cfg, onnx_dir)
        if fp32 is None:
            results.append({"name": name, "error": f"missing {ckpt}"})
            continue
        row = {"name": name, "fp32_onnx": str(fp32)}
        row["ort_fp32_ms"] = ort_latency(fp32, args.warmup, args.iters)
        print(f"  ORT FP32: {row['ort_fp32_ms']:.3f} ms")

        # Dynamic INT8
        dyn_path = int8_dir / f"{name}_dyn_int8.onnx"
        quantize_dynamic(str(fp32), str(dyn_path), weight_type=QuantType.QInt8)
        row["ort_dyn_int8_ms"] = ort_latency(dyn_path, args.warmup, args.iters)
        row["dyn_int8_onnx"] = str(dyn_path)
        print(f"  ORT dyn INT8: {row['ort_dyn_int8_ms']:.3f} ms")

        # Static INT8 with CIFAR calibration
        pre_path = int8_dir / f"{name}_pre.onnx"
        static_path = int8_dir / f"{name}_static_int8.onnx"
        try:
            quant_pre_process(str(fp32), str(pre_path))
            reader = CifarCalibReader(
                ROOT / "data",
                input_name="input",
                max_batches=args.calib_batches,
            )
            # duck-type for ORT CalibrationDataReader
            class _Reader:
                def __init__(self, inner):
                    self.inner = inner

                def get_next(self):
                    return self.inner.get_next()

            quantize_static(
                str(pre_path),
                str(static_path),
                _Reader(reader),
                weight_type=QuantType.QInt8,
                activation_type=QuantType.QUInt8,
            )
            row["ort_static_int8_ms"] = ort_latency(static_path, args.warmup, args.iters)
            row["static_int8_onnx"] = str(static_path)
            print(f"  ORT static INT8: {row['ort_static_int8_ms']:.3f} ms")
        except Exception as e:
            row["ort_static_int8_error"] = str(e)
            print(f"  ORT static INT8 FAILED: {e}")

        results.append(row)

    out_json = ROOT / "outputs" / "ort_int8_latency.json"
    out_json.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    md = ROOT / "outputs" / "边缘ORT_INT8延迟.md"
    lines = [
        "# ORT CPU INT8 延迟（CIFAR 32×32, batch=1）",
        "",
        "| Model | ORT FP32 (ms) | ORT dyn INT8 (ms) | ORT static INT8 (ms) |",
        "|-------|---------------|-------------------|----------------------|",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['name']} | ERR | ERR | ERR |")
            continue
        s = f"{r['ort_static_int8_ms']:.3f}" if "ort_static_int8_ms" in r else "FAIL"
        lines.append(
            f"| {r['name']} | {r['ort_fp32_ms']:.3f} | {r['ort_dyn_int8_ms']:.3f} | {s} |"
        )
    lines += [
        "",
        "说明：CPUExecutionProvider 上的 ORT 整数量化推理（非 TensorRT/NPU 板端）。",
        "static INT8 使用 CIFAR-100 校准；dyn INT8 主要为权重量化。",
        f"JSON：`{out_json.relative_to(ROOT)}`",
        "",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
