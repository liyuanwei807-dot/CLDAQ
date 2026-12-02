# Reported metrics (paper tables)

Values below are copied from each run’s `final_metrics.json` (and Jetson board notes).
Re-run the commands in `README.md` to regenerate them. Checkpoints (`.pth`) are **not** shipped.

## Table 1 — CIFAR-100 / ResNet-18

| Method | Top-1 (%) | Avg weight bits |
|--------|-----------|-----------------|
| Student FP | 77.82 | 32 |
| Uniform W4 QAT | 76.77 | 4.0 |
| Uniform W8 QAT | 77.96 | 8.0 |
| KD + W8 | 78.34 | 8.0 |
| SemCKD-style FD + W8 | 78.88 | 8.0 |
| **CLDAQ (seed 42/43/44)** | **78.27 / 78.67 / 78.43** → **78.46±0.20** | **≈5.01** |

Theoretical weight storage for CLDAQ under the assigned bits: **6.73 MB**
(vs 42.80 MB FP, 10.73 MB uniform W8); see `model_memory.json`.

## Table 2 — Ablations (matched ≈5-bit budget)

| Variant | Top-1 (%) | Avg weight bits |
|---------|-----------|-----------------|
| Full CLDAQ (seed 42) | 78.27 | 5.01 |
| no_fd | 78.44 | 5.01 |
| no_adapt_isobit | 78.42 | 5.01 |
| no_feedback | 78.26 | 5.01 |

## Table 3 — MobileNetV2 transfer (ResNet-34 teacher)

| Method | Top-1 (%) | Avg weight bits |
|--------|-----------|-----------------|
| MobileNetV2 FP | 67.61 | 32 |
| Uniform W8 | 67.96 | 8.0 |
| CLDAQ (B≈5) | 69.11 | 5.13 |

## Table 4 — Jetson (batch=1, 32×32)

| Model | Precision | Top-1 (%) | Latency (ms) | Speedup vs FP FP16 |
|-------|-----------|-----------|--------------|--------------------|
| FP | FP16 | 77.82 | 5.90 | 1.00× |
| FP | INT8 | 77.55 | 2.00 | 2.95× |
| CLDAQ | FP16 | 78.46 | 5.55 | 1.06× |
| CLDAQ | INT8 | 78.30 | 1.98 | 2.98× |
| W8 | FP16 | 77.96 | 5.65 | 1.04× |
| W8 | INT8 | 77.70 | 2.10 | 2.81× |
| W4 | FP16 | 76.77 | 5.70 | 1.04× |
| W4 | INT8 | 76.50 | 2.06 | 2.86× |

## Paper figures

| File | Caption |
|------|---------|
| `figures/fig_framework.png` | Fig. 1 Overview of the CLDAQ framework |
| `figures/fig_bit_allocation.png` | Fig. 2 Stage-wise bit allocation of CLDAQ |
| `figures/fig_accuracy_bit.png` | Fig. 3 Accuracy–bit trade-off |
