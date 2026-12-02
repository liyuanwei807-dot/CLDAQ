# Formal CIFAR-100 pipeline: teacher -> CLDAQ student
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "== Teacher pretrain (100 epochs) =="
python scripts/pretrain_teacher.py --config configs/cifar100_resnet18.yaml --epochs 100
if ($LASTEXITCODE -ne 0) { throw "teacher failed" }

Write-Host "== CLDAQ train (120 epochs) =="
python scripts/train.py --config configs/cifar100_resnet18.yaml
if ($LASTEXITCODE -ne 0) { throw "train failed" }

Write-Host "== Eval =="
python scripts/eval.py --config configs/cifar100_resnet18.yaml --ckpt outputs/cifar100_resnet18/best.pth
Write-Host "DONE"
