#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
DATA="data/processed_2k"

for branch in both spatial freq; do
  out="runs/resnet18_${branch}"
  echo "========== train: ${branch} =========="
  "$PY" src/train.py \
    --data "$DATA" \
    --out "$out" \
    --backbone resnet18 \
    --branch "$branch" \
    --epochs 15 \
    --batch 64 \
    --workers 4

  echo "========== evaluate: ${branch} =========="
  "$PY" src/evaluate.py \
    --data "$DATA" \
    --ckpt "$out/best.pt" \
    --out "$out/test" \
    --workers 4
done
