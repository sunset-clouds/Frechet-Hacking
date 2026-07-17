#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs/released_imf_xl_eval}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
smoke=0
[[ "$NUM_SAMPLES" == "50000" ]] || smoke=1

for variant in FD-Inception FD-SIM; do
  VARIANT="$variant" OUTPUT_ROOT="$OUTPUT_ROOT" \
    bash "$REPO_ROOT/scripts/generate_released_imf_xl.sh"

  suffix="${variant,,}"
  suffix="${suffix//-/_}"
  image_dir="$OUTPUT_ROOT/ImageNet_iMF-sdvae_iMF-XL-2_released_imf_xl_${suffix}_${NUM_SAMPLES}_cfg"
  IMAGE_DIR="$image_dir" RUN_NAME="iMF-XL_${variant}_${NUM_SAMPLES}" \
    EXPECTED_SAMPLES="$NUM_SAMPLES" SMOKE="$smoke" \
    bash "$REPO_ROOT/scripts/eval_representations.sh"
done
