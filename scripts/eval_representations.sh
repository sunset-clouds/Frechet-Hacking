#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
NUM_GPUS="${NUM_GPUS:-4}"
IMAGE_DIR="${IMAGE_DIR:?Set IMAGE_DIR to a flat directory containing generated PNG files}"
RUN_NAME="${RUN_NAME:-$(basename "$IMAGE_DIR")}"
RESULT_ROOT="${RESULT_ROOT:-$REPO_ROOT/results/representation_eval}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WORKERS="${WORKERS:-4}"
EXPECTED_SAMPLES="${EXPECTED_SAMPLES:-50000}"
cd "$REPO_ROOT"

EXTRA_ARGS=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--allow_nonstandard_sample_count)
fi

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
  eval_representations.py \
  --image_dir "$IMAGE_DIR" \
  --stats_root "$REPO_ROOT/data/fid_stats" \
  --batch_size "$BATCH_SIZE" \
  --workers "$WORKERS" \
  --expected_samples "$EXPECTED_SAMPLES" \
  --output_json "$RESULT_ROOT/${RUN_NAME}.json" \
  --output_csv "$RESULT_ROOT/${RUN_NAME}.csv" \
  "${EXTRA_ARGS[@]}"
