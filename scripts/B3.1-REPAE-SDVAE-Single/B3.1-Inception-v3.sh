#!/usr/bin/env bash
#SBATCH --job-name=B3.1-REPAE-SDVAE-Single-Inception-v3
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b3,gpubase_h100_b4,gpubase_h100_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=29:49:59
#SBATCH --gres=gpu:h100:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/B3.1-REPAE-SDVAE-Single/B3.1-REPAE-SDVAE-Single-Inception-v3_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/B3.1-REPAE-SDVAE-Single/B3.1-REPAE-SDVAE-Single-Inception-v3_%j.err

set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
VENV="$ROOT/.venv"

cd "$ROOT"
source "$VENV/bin/activate"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export HF_HOME="/home/jiyichen/scratch/hf_cache"
export TORCH_HOME="/home/jiyichen/scratch/torch_cache"
export XDG_CACHE_HOME="/home/jiyichen/scratch/cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1


TOKENIZER_NAME="repae-sdvae"
EXTRACTOR_NAME="Inception-v3"

TOKENIZER_CKPT="/home/jiyichen/scratch/fdrec/checkpoints/klvae/repae-sdvae"
GENERATOR_CKPT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/assets/imf/official-pytorch/iMF-B-2.pt"

test -f "$TOKENIZER_CKPT/config.json" || {
    echo "Missing REPAE-SDVAE config: $TOKENIZER_CKPT/config.json" >&2
    exit 1
}

test -f "$TOKENIZER_CKPT/diffusion_pytorch_model.safetensors" || {
    echo "Missing REPAE-SDVAE weights: $TOKENIZER_CKPT/diffusion_pytorch_model.safetensors" >&2
    exit 1
}

test -f "$GENERATOR_CKPT" || {
    echo "Missing generator checkpoint: $GENERATOR_CKPT" >&2
    exit 1
}

echo "Job: $SLURM_JOB_ID"
echo "tokenizer_name: $TOKENIZER_NAME"
echo "extractor_name: $EXTRACTOR_NAME"
echo "Python: $(which python)"

torchrun --standalone --nnodes=1 --nproc_per_node=gpu main.py \
    --fd_loss_type "ema" \
    --lr 1e-6 \
    --global_batch_size 32 \
    --generator_name "iMF-B-2" \
    --tokenizer_name "$TOKENIZER_NAME" \
    --extractor_name "$EXTRACTOR_NAME" \
    --fd_weight 1.0 \
    --rec_weight 0.0 \
    --perceptual_weight 0.0 \
    --disc_weight 0.0 \
    --lecam_loss_weight 0.0 \
    --disc_cr_loss_weight 0.0 \
    --epochs 5 \
    --training_mode "encoder_decoder" \
    --checkpoint_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/checkpoint/B3.1-REPAE-SDVAE-Single" \
    --results_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/results/B3.1-REPAE-SDVAE-Single" \
    --saver_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/B3.1-REPAE-SDVAE-Single" \
    --generator_ckpt_path "$GENERATOR_CKPT" \
    --tokenizer_ckpt_path "$TOKENIZER_CKPT" 
