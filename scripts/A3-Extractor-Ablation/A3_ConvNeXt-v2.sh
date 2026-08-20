#!/usr/bin/env bash
#SBATCH --job-name=A3_ConvNeXt-v2
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b3,gpubase_h100_b4,gpubase_h100_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=23:59:59
#SBATCH --gres=gpu:h100:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A3-Extractor-Ablation/A3_ConvNeXt-v2_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A3-Extractor-Ablation/A3_ConvNeXt-v2_%j.err

set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
VENV="$ROOT/.venv"

cd "$ROOT"
source "$VENV/bin/activate"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN

EXTRACTOR_NAME="ConvNeXt-v2"

TRAINING_MODE="decoder_only"
GENERATOR_NAME="iMF-B-2"

echo "Job: $SLURM_JOB_ID"
echo "training_mode: $TRAINING_MODE"
echo "Python: $(which python)"

torchrun --standalone --nnodes=1 --nproc_per_node=gpu main.py \
    --fd_weight "1.0" \
    --fd_loss_type "ema" \
    --lr 1e-6 \
    --global_batch_size 64 \
    --tokenizer_name "iMF-sdvae" \
    --generator_name "$GENERATOR_NAME" \
    --extractor_name "$EXTRACTOR_NAME" \
    --rec_weight 0.0 \
    --perceptual_weight 0.0 \
    --disc_weight 0.0 \
    --lecam_loss_weight 0.0 \
    --disc_cr_loss_weight 0.0 \
    --epochs 5 \
    --training_mode "$TRAINING_MODE" \
    --checkpoint_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/checkpoint/A3-Extractor-Ablation" \
    --results_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/results/A3-Extractor-Ablation" \
    --saver_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation" \
    --generator_ckpt_path "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/assets/imf/official-pytorch/$GENERATOR_NAME.pt"
