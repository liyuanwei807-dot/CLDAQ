# CLDAQ

**Coupling Cross-Layer Distillation and Mixed-Precision Quantization under an Explicit Bit Budget**

Official code for the CLDAQ framework: SemCKD-style cross-layer feature distillation co-trained with mixed-precision quantization-aware training (QAT) under an average weight-bit budget \(B \approx 5\), using a shared layer-sensitivity score and periodic bit feedback.

Paper metrics and figure assets used in the manuscript are summarized in [`outputs/RESULTS.md`](outputs/RESULTS.md).

## Requirements

- Python 3.9+
- PyTorch 2.x + torchvision
- CUDA GPU recommended for full 120-epoch runs (CPU works for smoke tests)

```bash
pip install -r requirements.txt
```

## Repository layout

```
cldaq/                 # library
  models/              # ResNet / MobileNet + feature hooks
  quant/               # FakeQuant, sensitivity, bit allocation
  distill/             # cross-layer feature distillation loss
  utils/               # data loaders, metrics
configs/               # YAML experiment configs
scripts/               # train / eval / baselines / figures
outputs/               # logged metrics + paper figures (no large .pth)
data/                  # CIFAR-100 downloaded here on first run (gitignored)
```

## Quick start

```bash
# Offline smoke test (no dataset download)
python scripts/smoke_test.py

# Short end-to-end run on CIFAR-100 (downloads data once)
python scripts/pretrain_teacher.py --config configs/cifar100_resnet18.yaml --quick
python scripts/train.py --config configs/cifar100_resnet18.yaml --quick
```

## Reproduce paper experiments (CIFAR-100)

All compared methods share the same ResNet-34 teacher checkpoint, data splits, and schedule unless noted.

### 1) Teacher

```bash
python scripts/pretrain_teacher.py --config configs/cifar100_resnet18.yaml --epochs 100
# writes outputs/cifar100_resnet18/teacher.pth
```

### 2) CLDAQ (ResNet-18, three seeds)

```bash
python scripts/train.py --config configs/cifar100_resnet18.yaml --seed 42
python scripts/train.py --config configs/cifar100_resnet18.yaml --seed 43 \
  --output_dir outputs/cifar100_resnet18_seed43
python scripts/train.py --config configs/cifar100_resnet18.yaml --seed 44 \
  --output_dir outputs/cifar100_resnet18_seed44
```

### 3) Baselines & ablations

```bash
# Uniform / FP baselines
python scripts/train_baseline_fp.py --config configs/cifar100_resnet18.yaml
python scripts/train_baseline_uniform_qat.py --config configs/cifar100_resnet18.yaml --bit 8
python scripts/train_baseline_uniform_qat.py --config configs/cifar100_resnet18.yaml --bit 4

# KD+W8 and SemCKD-style+W8
python scripts/run_related_baselines.py

# Matched ≈5-bit ablations (no_fd / no_adapt / no_feedback)
python scripts/run_ablations.py

# Multi-seed CLDAQ + iso-bit no_adapt (paper Table 1/2 helpers)
python scripts/run_strengthen.py
```

### 4) MobileNetV2 transfer

```bash
python scripts/train.py --config configs/cifar100_mobilenetv2.yaml \
  --output_dir outputs/cifar100_mobilenetv2_b5
python scripts/run_mobilenet_baselines.py
```

### 5) Eval / memory / figures

```bash
python scripts/eval.py --config configs/cifar100_resnet18.yaml \
  --ckpt outputs/cifar100_resnet18/best.pth
python scripts/compute_model_memory.py
python scripts/plot_paper_figures.py
```

Each run writes:

- `outputs/<exp>/final_metrics.json` — Top-1, avg bits, latency
- `outputs/<exp>/history.json`
- `outputs/<exp>/best.pth` (local only; **not** in git)

## Method ↔ code map

| Component | Location |
|-----------|----------|
| Cross-layer attention FD | `cldaq/distill/losses.py` |
| Layer sensitivity | `cldaq/quant/sensitivity.py` |
| Mixed-precision allocate / apply | `allocate_bits`, `apply_bit_config` |
| Periodic bit feedback | `scripts/train.py` (`feedback_interval`) |
| Latency / size helpers | `cldaq/utils/metrics.py` |

## Config knobs

Edit `configs/cifar100_resnet18.yaml` (or MobileNetV2):

| Key | Meaning |
|-----|---------|
| `quant.avg_bit_budget` | average weight-bit budget (e.g. 5.0) |
| `quant.bits_candidate` | discrete bits, default `[4, 8]` |
| `distill.lambda_kd` / `lambda_fd` | KD / FD loss weights |
| `distill.feedback_interval` | epochs between bit reallocations |

## Notes

1. CIFAR-100 is downloaded automatically into `data/` (ignored by git).
2. If `outputs/.../teacher.pth` exists, `train.py` loads it unless `--teacher_ckpt` is set.
3. Training uses FakeQuant QAT; on-device speedups depend on the deployment stack (TensorRT / ONNX Runtime / etc.). Jetson numbers in `outputs/RESULTS.md` are board measurements.
4. Full 120-epoch jobs need a GPU.

## Citation

If you use this code, please cite the manuscript:

> Coupling Cross-Layer Distillation and Mixed-Precision Quantization under an Explicit Bit Budget.

## License

MIT — see [LICENSE](LICENSE).
