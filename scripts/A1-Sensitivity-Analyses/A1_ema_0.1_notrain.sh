#!/usr/bin/env bash
#SBATCH --job-name=A1_ema_0.1_notrain_encoder_decoder
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b2,gpubase_h100_b3,gpubase_h100_b4,gpubase_h100_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=5:00:00
#SBATCH --gres=gpu:h100:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A1-Sensitivity-Analyses/A1_ema_0.1_notrain_encoder_decoder_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A1-Sensitivity-Analyses/A1_ema_0.1_notrain_encoder_decoder_%j.err

set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
VENV="$ROOT/.venv"

cd "$ROOT"
source "$VENV/bin/activate"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN

FD_WEIGHT=0.1
FD_LOSS_TYPE="ema"

echo "Job: $SLURM_JOB_ID"
echo "fd_weight: $FD_WEIGHT"
echo "fd_loss_type: $FD_LOSS_TYPE"
echo "Python: $(which python)"

torchrun --standalone --nnodes=1 --nproc_per_node=gpu main_notrain.py \
    --fd_weight "$FD_WEIGHT" \
    --fd_loss_type "$FD_LOSS_TYPE" \
    --lr 1e-6 \
    --global_batch_size 32 \
    --tokenizer_name "iMF-sdvae" \
    --generator_name "iMF-B-2" \
    --extractor_name "Inception-v3" \
    --rec_weight 0.0 \
    --perceptual_weight 0.0 \
    --disc_weight 0.0 \
    --lecam_loss_weight 0.0 \
    --disc_cr_loss_weight 0.0 \
    --epochs 1 \
    --training_mode "encoder_decoder" \
    --checkpoint_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/checkpoint/A1-Sensitivity-Analyses" \
    --results_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/results/A1-Sensitivity-Analyses" \
    --saver_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A1-Sensitivity-Analyses"
