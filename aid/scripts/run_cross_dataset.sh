#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
ROOT="data/genimage"
MAX=1000
GENS="BigGAN Midjourney stable_diffusion_v_1_4 stable_diffusion_v_1_5 VQDM"

run_eval() {
  name="$1"
  ckpt="$2"
  shift 2
  echo "========== ${name} =========="
  "$PY" src/evaluate_cross_dataset.py \
    --ckpt "runs/${ckpt}/best.pt" \
    --root "$ROOT" \
    --out "runs/cross_dataset/${name}" \
    --max-per-class "$MAX" \
    --workers 4 \
    "$@"
}

# L2 + L3 + L5 clean: spatial / dual / freq
run_eval spatial_clean convnext_spatial_robust --generators $GENS --conditions clean
run_eval dual_clean convnext_legacy_robust --generators $GENS --conditions clean
run_eval freq_clean convnext_freq_robust_s42 --generators $GENS --conditions clean

if [ -f "runs/convnext_block_dct/best.pt" ]; then
  run_eval block_dct_clean convnext_block_dct --generators $GENS --conditions clean
fi

# L4: Midjourney + recompression
run_eval dual_midjourney_degraded convnext_legacy_robust \
  --generators Midjourney \
  --conditions clean jpeg90 jpeg70 jpeg50 blur1.0
