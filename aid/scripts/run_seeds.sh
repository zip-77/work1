#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
DATA="data/processed_2k"

run_one() {
  name="$1"
  seed="$2"
  shift 2
  out="runs/${name}"
  echo "========== ${name} (seed ${seed}) =========="
  "$PY" src/train.py \
    --data "$DATA" \
    --out "$out" \
    --backbone convnext_tiny \
    --epochs 15 \
    --batch 32 \
    --workers 4 \
    --seed "$seed" \
    "$@"
  "$PY" src/evaluate.py \
    --data "$DATA" \
    --ckpt "$out/best.pt" \
    --out "$out/test" \
    --workers 4
  "$PY" src/evaluate_robust.py \
    --data "$DATA" \
    --ckpt "$out/best.pt" \
    --out "$out/robustness" \
    --workers 4
}

# 3 seed：纯空间 + 增广（seed 42 已有 convnext_spatial_robust）
run_one convnext_spatial_robust_s43 43 \
  --branch spatial --aug robust
run_one convnext_spatial_robust_s44 44 \
  --branch spatial --aug robust

# 3 seed：双分支 + 增广（seed 42 已有 convnext_legacy_robust）
run_one convnext_legacy_robust_s43 43 \
  --branch both --freq-mode legacy --fusion concat --aug robust
run_one convnext_legacy_robust_s44 44 \
  --branch both --freq-mode legacy --fusion concat --aug robust

# 频率单分支 + 增广（三个 seed，用于判断频率分支本身的信息量）
run_one convnext_freq_robust_s42 42 \
  --branch freq --aug robust
run_one convnext_freq_robust_s43 43 \
  --branch freq --aug robust
run_one convnext_freq_robust_s44 44 \
  --branch freq --aug robust
