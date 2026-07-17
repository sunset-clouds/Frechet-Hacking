#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
NUM_GPUS="${NUM_GPUS:-4}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
SEED="${SEED:-1}"
VARIANT="${VARIANT:-FD-SIM}"
SD_VAE_PATH="${SD_VAE_PATH:?Set SD_VAE_PATH to a local sd-vae-ft-mse directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs/released_imf_xl_eval}"

case "$VARIANT" in
  FD-Inception|FD-SIM) ;;
  *) echo "VARIANT must be FD-Inception or FD-SIM" >&2; exit 2 ;;
esac

CKPT="${CKPT:-$REPO_ROOT/checkpoints/post-trained/iMF-XL_${VARIANT}.pth}"
EVAL_NAME="released_imf_xl_${VARIANT,,}_${NUM_SAMPLES}"
EVAL_NAME="${EVAL_NAME//-/_}"
IMAGE_DIR="$OUTPUT_ROOT/ImageNet_iMF-sdvae_iMF-XL-2_${EVAL_NAME}_cfg"

for path in "$CKPT" "$SD_VAE_PATH"; do
  [[ -e "$path" ]] || { echo "Required asset not found: $path" >&2; exit 1; }
done
(( GLOBAL_BATCH_SIZE % NUM_GPUS == 0 )) || {
  echo "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS" >&2; exit 2;
}

mkdir -p "$OUTPUT_ROOT"
cd "$REPO_ROOT"
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
  eval_generation.py \
  --generator_name iMF-XL-2 \
  --generator_ckpt_path "$CKPT" \
  --tokenizer_name iMF-sdvae \
  --tokenizer_ckpt_path "$SD_VAE_PATH" \
  --generation_dir "$OUTPUT_ROOT" \
  --eval_name "$EVAL_NAME" \
  --eval_num_samples "$NUM_SAMPLES" \
  --global_batch_size "$GLOBAL_BATCH_SIZE" \
  --seed "$SEED" \
  --sampling_protocol fd_loss \
  --generation_dtype bf16 \
  --skip_npz \
  --use_cfg

count=$(find "$IMAGE_DIR" -maxdepth 1 -type f -name '*.png' | wc -l | tr -d ' ')
[[ "$count" == "$NUM_SAMPLES" ]] || {
  echo "Expected $NUM_SAMPLES PNG files in $IMAGE_DIR, found $count" >&2; exit 1;
}
printf '%s\n' "$IMAGE_DIR"
