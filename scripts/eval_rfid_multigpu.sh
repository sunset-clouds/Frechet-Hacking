#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GEN_PYTHON="${GEN_PYTHON:-python}"
FID_PYTHON="${FID_PYTHON:-$GEN_PYTHON}"
NUM_GPUS="${NUM_GPUS:-4}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-64}"
WORKERS="${WORKERS:-8}"
TOKENIZER_NAME="${TOKENIZER_NAME:-iMF-sdvae}"
EVAL_NAME="${EVAL_NAME:-pretrained50k}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs/reconstruction}"

: "${IMAGENET_ROOT:?Set IMAGENET_ROOT to the directory containing val/}"
: "${SD_VAE_PATH:?Set SD_VAE_PATH to the local Diffusers SD-VAE directory}"
: "${FID_REF:?Set FID_REF to VIRTUAL_imagenet256_labeled.npz}"
: "${FID_GRAPH:?Set FID_GRAPH to classify_image_graph_def.pb}"

for path in "$IMAGENET_ROOT/val" "$SD_VAE_PATH" "$FID_REF" "$FID_GRAPH"; do
  if [[ ! -e "$path" ]]; then
    echo "Required asset not found: $path" >&2
    exit 1
  fi
done
if (( NUM_GPUS < 1 || NUM_SAMPLES < 2 || GLOBAL_BATCH_SIZE < 1 )); then
  echo "NUM_GPUS, NUM_SAMPLES, and GLOBAL_BATCH_SIZE must be positive" >&2
  exit 1
fi
if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
  echo "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS" >&2
  exit 1
fi

if [[ -n "${EVAL_CHECKPOINT:-}" ]]; then
  if [[ ! -f "$EVAL_CHECKPOINT" ]]; then
    echo "Decoder evaluation checkpoint not found: $EVAL_CHECKPOINT" >&2
    exit 1
  fi
fi

SAMPLE_DIR="$OUTPUT_ROOT/ImageNet_${TOKENIZER_NAME}_256_${EVAL_NAME}"
SAMPLE_NPZ="${SAMPLE_DIR}.npz"
RESULT_JSON="$SAMPLE_DIR/rfid.json"

mkdir -p "$OUTPUT_ROOT"
cd "$REPO_ROOT"

echo "Reconstructing $NUM_SAMPLES ImageNet validation images on $NUM_GPUS GPU(s)..."
REC_CMD=(
  "$GEN_PYTHON" -m torch.distributed.run
  --standalone
  --nproc_per_node="$NUM_GPUS"
  eval_reconstruction.py
  --dataset_dir "$IMAGENET_ROOT"
  --tokenizer_name "$TOKENIZER_NAME"
  --tokenizer_ckpt_path "$SD_VAE_PATH"
  --reconstruction_dir "$OUTPUT_ROOT"
  --eval_name "$EVAL_NAME"
  --eval_num_samples "$NUM_SAMPLES"
  --global_batch_size "$GLOBAL_BATCH_SIZE"
  --workers "$WORKERS"
)
if [[ -n "${EVAL_CHECKPOINT:-}" ]]; then
  REC_CMD+=(--eval_checkpoint "$EVAL_CHECKPOINT")
fi
"${REC_CMD[@]}"

if [[ ! -s "$SAMPLE_NPZ" ]]; then
  echo "Reconstruction finished without the expected NPZ: $SAMPLE_NPZ" >&2
  exit 1
fi

echo "Computing OpenAI rFID/IS..."
"$FID_PYTHON" -u eval_fid.py \
  --sample_npz "$SAMPLE_NPZ" \
  --fid_reference_path "$FID_REF" \
  --inception_graph_path "$FID_GRAPH" \
  --fid_batch_size "$FID_BATCH_SIZE" \
  --metric_name rFID \
  --output_json "$RESULT_JSON"

echo "rFID evaluation complete: $RESULT_JSON"
cat "$RESULT_JSON"
