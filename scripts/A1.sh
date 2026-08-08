#!/usr/bin/env bash
#SBATCH --job-name=A1
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b3,gpubase_h100_b4,gpubase_h100_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=/scratch/%u/slurm_logs/gfl_fd_ablation_%j.out
#SBATCH --error=/scratch/%u/slurm_logs/gfl_fd_ablation_%j.err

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

torchrun --standalone --nnodes=1 --nproc_per_node=1 main.py \
  --fd_weight "$FD_WEIGHT" \
  --fd_loss_type "$FD_LOSS_TYPE"