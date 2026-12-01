#!/usr/bin/env bash
# Run from any directory after activating the Python environment.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
TORCHRUN="${TORCHRUN:-torchrun}"
NUM_GPUS="${NUM_GPUS:-1}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data/imagenet}"
TOKENIZER_NAME="${TOKENIZER_NAME:-iMF-sdvae}"
TOKENIZER_CKPT="${TOKENIZER_CKPT:-$REPO_ROOT/checkpoints/sd-vae-ft-mse}"
FID_STATS_DIR="${FID_STATS_DIR:-$REPO_ROOT/reference_stats}"
EXTRACTOR_NAME="${EXTRACTOR_NAME:-SigLIP2,MAE,Inception-v3}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/gan_paired}"

exec "$TORCHRUN" --standalone --nproc_per_node="$NUM_GPUS" main.py \
  --dataset_dir "$DATA_ROOT" \
  --tokenizer_name "$TOKENIZER_NAME" --tokenizer_ckpt_path "$TOKENIZER_CKPT" \
  --training_mode encoder_decoder --extractor_name "$EXTRACTOR_NAME" \
  --fd_weight 0 --rec_weight 1 --perceptual_weight 1 --disc_weight 0.7 \
  --fd_loss_type ema --fd_ema_beta 0.999 --fd_queue_size 50000 --fd_norm_eps 0.01 \
  --global_batch_size 32 --epochs 5 --eval_epochs 1 --lr 1e-6 --seed 3407 \
  --fid_stats_dir "$FID_STATS_DIR" \
  --checkpoint_dir "$OUTPUT_DIR/checkpoints" --results_dir "$OUTPUT_DIR/results" \
  --saver_dir "$OUTPUT_DIR/logs" --yaml_dir "$OUTPUT_DIR/configs" \
  "$@"
