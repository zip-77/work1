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

# 2x2 消融：融合方式（concat/gated）× 训练增广（basic/robust），均不加辅助头
run_one convnext_robust \
  --branch both --freq-mode laplacian --fusion concat --aug robust

run_one convnext_gate_basic \
  --branch both --freq-mode laplacian --fusion gated --aug basic

run_one convnext_gate_noaux \
  --branch both --freq-mode laplacian --fusion gated --aug robust
