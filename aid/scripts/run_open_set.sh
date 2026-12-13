#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
OPEN="data/open_set"

run_fold_branch() {
  fold="$1"
  branch="$2"
  data="${OPEN}/without_${fold}"
  name="openset_${fold}_${branch}"
  out="runs/${name}"
  echo "========== ${name} =========="
  "$PY" src/train.py \
    --data "$data" \
    --out "$out" \
    --backbone convnext_tiny \
    --branch "$branch" \
    --freq-mode legacy \
    --fusion concat \
    --aug robust \
    --epochs 15 \
    --batch 32 \
    --workers 4 \
    --seed 42
  "$PY" src/evaluate.py \
    --data "$data" \
    --ckpt "$out/best.pt" \
    --out "$out/test" \
    --workers 4
  "$PY" src/evaluate_open_set.py \
    --ckpt "$out/best.pt" \
    --known-dir "${data}/test_known" \
    --unknown-dir "${data}/test_unknown" \
    --out "$out/open_set" \
    --workers 4
}

for fold in dalle sdxl sd35; do
  run_fold_branch "$fold" spatial
  run_fold_branch "$fold" both
  run_fold_branch "$fold" freq
done
