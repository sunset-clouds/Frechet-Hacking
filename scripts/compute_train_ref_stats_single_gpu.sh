#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCHRUN="${TORCHRUN:-$REPO_ROOT/.venv/bin/torchrun}"
DATA_ROOT="${DATA_ROOT:-/datasets/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reference_stats/training/fid_stats}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

run_stats() {
    local model="$1"
    local target_size="$2"
    local output_name="$3"

    "$TORCHRUN" --standalone --nproc_per_node=1 compute_repr_stats.py \
        --model "$model" \
        --data_path "$DATA_ROOT" \
        --img_size 256 \
        --target_size "$target_size" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --output_dir "$OUTPUT_DIR" \
        --output_name "$output_name"
}

run_stats inception 299 train_inception_stats.npz
run_stats convnext 224 train_convnext_in256_t224_stats.npz
run_stats vit_large_patch14_dinov2.lvd142m 256 train_vit_large_patch14_dinov2_lvd142m_in256_t256_stats.npz
run_stats vit_large_patch16_224.mae 224 train_vit_large_patch16_224_mae_in256_t224_stats.npz
run_stats vit_so400m_patch16_siglip_256.v2_webli 224 train_vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz
run_stats vit_large_patch14_clip_224.openai 256 train_vit_large_patch14_clip_224_openai_in256_t256_stats.npz
