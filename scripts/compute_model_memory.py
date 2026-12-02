"""Compute ResNet-18 weight storage (MB) under FP / W8 / W4 / CLDAQ bit maps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cldaq.models.backbones import build_model  # type: ignore
from cldaq.quant.fake_quant import QuantConv2d, QuantLinear, apply_bit_config, quantize_model  # type: ignore


def weight_storage_mb(model, default_bit: int | None = None) -> dict:
    """Estimate deployed weight storage.

    Quantized Conv/Linear weights counted at their bit-width; biases and BN at FP32.
    """
    q_bits = 0
    q_params = 0
    other_bytes = 0
    for module in model.modules():
        if isinstance(module, QuantConv2d):
            n = module.conv.weight.numel()
            bit = int(default_bit if default_bit is not None else module.weight_fake.bit)
            q_params += n
            q_bits += n * bit
            if module.conv.bias is not None:
                other_bytes += module.conv.bias.numel() * 4
        elif isinstance(module, QuantLinear):
            n = module.linear.weight.numel()
            bit = int(default_bit if default_bit is not None else module.weight_fake.bit)
            q_params += n
            q_bits += n * bit
            if module.linear.bias is not None:
                other_bytes += module.linear.bias.numel() * 4

    import torch.nn as nn

    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            for p in module.parameters(recurse=False):
                other_bytes += p.numel() * 4

    weight_bytes = q_bits / 8.0 + other_bytes
    avg_bit = (q_bits / q_params) if q_params else 32.0
    return {
        "quant_params": q_params,
        "avg_weight_bit": round(avg_bit, 3),
        "weight_mb": round(weight_bytes / (1024 * 1024), 3),
        "other_fp32_mb": round(other_bytes / (1024 * 1024), 3),
    }


def main():
    bit_path = ROOT / "outputs" / "cifar100_resnet18" / "bit_config_ep120.json"
    bit_cfg = json.loads(bit_path.read_text(encoding="utf-8"))["bit_config"]

    student = build_model("resnet18", num_classes=100)
    qmodel = quantize_model(student, bit_config={k: 8 for k in bit_cfg}, default_bit=8, act_bit=8)

    rows = []
    rows.append(("FP", weight_storage_mb(qmodel, default_bit=32)))

    apply_bit_config(qmodel, {k: 8 for k in bit_cfg}, act_bit=8)
    rows.append(("Uniform W8", weight_storage_mb(qmodel)))

    apply_bit_config(qmodel, {k: 4 for k in bit_cfg}, act_bit=8)
    rows.append(("Uniform W4", weight_storage_mb(qmodel)))

    apply_bit_config(qmodel, bit_cfg, act_bit=8)
    rows.append(("CLDAQ", weight_storage_mb(qmodel)))

    out = {
        "method": "theoretical_weight_storage",
        "notes": "Conv/Linear weights at assigned bits; BN/bias FP32",
    }
    table = []
    for name, m in rows:
        table.append({"name": name, **m})
        print(f"{name}: avg_bit={m['avg_weight_bit']:.3f} weight={m['weight_mb']:.3f} MB")

    out["rows"] = table
    json_path = ROOT / "outputs" / "model_memory.json"
    md_path = ROOT / "outputs" / "模型内存体积.md"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    fp_mb = table[0]["weight_mb"]
    lines = [
        "# ResNet-18 权重存储体积（理论）",
        "",
        "Conv/Linear 权重按分配比特计；BN/bias 按 FP32。",
        "",
        "| Model | Avg bit | Weight (MB) | vs FP |",
        "|-------|---------|-------------|-------|",
    ]
    for r in table:
        ratio = r["weight_mb"] / fp_mb
        lines.append(
            f"| {r['name']} | {r['avg_weight_bit']:.2f} | **{r['weight_mb']:.2f}** | {ratio:.2f}× |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", json_path)
    print("Wrote", md_path)


if __name__ == "__main__":
    main()
