#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"

run_one() {
  echo "========== convnext_block_dct =========="
  "$PY" src/train.py \
    --data data/processed_2k \
    --out runs/convnext_block_dct \
    --backbone convnext_tiny \
    --branch both \
    --freq-mode block_dct \
    --fusion concat \
    --aug robust \
    --epochs 15 \
    --batch 32 \
    --workers 4 \
    --seed 42
  "$PY" src/evaluate.py \
    --data data/processed_2k \
    --ckpt runs/convnext_block_dct/best.pt \
    --out runs/convnext_block_dct/test \
    --workers 4
  "$PY" src/evaluate_robust.py \
    --data data/processed_2k \
    --ckpt runs/convnext_block_dct/best.pt \
    --out runs/convnext_block_dct/robustness \
    --workers 4
  "$PY" src/evaluate_cross_dataset.py \
    --ckpt runs/convnext_block_dct/best.pt \
    --root data/genimage \
    --out runs/cross_dataset/block_dct_clean \
    --generators BigGAN Midjourney stable_diffusion_v_1_4 stable_diffusion_v_1_5 VQDM \
    --conditions clean \
    --max-per-class 1000 \
    --workers 4
}

run_one
