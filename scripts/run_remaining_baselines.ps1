# Wait is manual: run after FP baseline finishes
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "== Uniform W8 QAT =="
python scripts/train_baseline_uniform_qat.py --config configs/cifar100_resnet18.yaml --bit 8 --epochs 120

Write-Host "== Uniform W4 QAT =="
python scripts/train_baseline_uniform_qat.py --config configs/cifar100_resnet18.yaml --bit 4 --epochs 120

Write-Host "Baselines done."
