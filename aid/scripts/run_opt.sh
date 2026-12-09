#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
DATA="data/processed_2k"

run_one() {
  name="$1"
  shift
  out="runs/${name}"
  echo "========== ${name} =========="
  "$PY" src/train.py \
    --data "$DATA" \
    --out "$out" \
    --backbone convnext_tiny \
    --epochs 15 \
    --batch 32 \
    --workers 4 \
    --seed 42 \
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

# 只换频域输入：隔离 Laplacian 的贡献
run_one convnext_lap \
  --branch both --freq-mode laplacian --fusion concat --aug basic

# 再加频率辅助头 + L2 归一化
run_one convnext_lap_aux \
  --branch both --freq-mode laplacian --fusion concat --aug basic \
  --aux-weight 0.3 --freq-l2

# 门控融合 + 退化增广 + 辅助头
run_one convnext_gate \
  --branch both --freq-mode laplacian --fusion gated --aug robust \
  --aux-weight 0.3 --freq-l2

# 在上一组基础上再加入 SRM 高通
run_one convnext_srm_gate \
  --branch both --freq-mode laplacian_srm --fusion gated --aug robust \
  --aux-weight 0.3 --freq-l2
