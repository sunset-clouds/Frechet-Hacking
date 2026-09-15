#!/usr/bin/env bash
#SBATCH --job-name=A4_encoder_decoder_SIM
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b4,gpubase_h100_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:h100:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A4-Holdout-Feature-Extractors/A4_encoder_decoder_SIM_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A4-Holdout-Feature-Extractors/A4_encoder_decoder_SIM_%j.err

set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
VENV="$ROOT/.venv"

cd "$ROOT"
source "$VENV/bin/activate"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN


TRAINING_MODE="encoder_decoder"
EXTRACTOR_NAME="SigLIP2,MAE,Inception-v3"
GENERATOR_NAME="iMF-B-2"


echo "Job: $SLURM_JOB_ID"
echo "training_mode: $TRAINING_MODE"
echo "Python: $(which python)"

torchrun --standalone --nnodes=1 --nproc_per_node=gpu main.py \
    --fd_loss_type "ema" \
    --lr 1e-6 \
    --global_batch_size 32 \
    --tokenizer_name "iMF-sdvae" \
    --generator_name "$GENERATOR_NAME" \
    --extractor_name "$EXTRACTOR_NAME" \
    --fd_weight 1.0 \
    --rec_weight 0.0 \
    --perceptual_weight 0.0 \
    --disc_weight 0.0 \
    --lecam_loss_weight 0.0 \
    --disc_cr_loss_weight 0.0 \
    --epochs 5 \
    --training_mode "$TRAINING_MODE" \
    --checkpoint_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/checkpoint/A4-Holdout-Feature-Extractors" \
    --results_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/results/A4-Holdout-Feature-Extractors" \
    --saver_dir "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A4-Holdout-Feature-Extractors" \
    --generator_ckpt_path "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/assets/imf/official-pytorch/$GENERATOR_NAME.pt" \
    --tokenizer_ckpt_path "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/assets/sd-vae-ft-mse"
