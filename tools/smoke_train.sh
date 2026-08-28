#!/usr/bin/env bash
#SBATCH --job-name=smoke_train
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b3,gpubase_h100_b4,gpubase_h100_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:h100:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/smoke_train_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/smoke_train_%j.err
#
# A few DDP training steps per tokenizer and training mode; each block ends in ALL PASS.
#   sbatch tools/smoke_train.sh
#   TOKS="sdvae vavae" MODES=decoder_only sbatch tools/smoke_train.sh
set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
cd "$ROOT"
source "$ROOT/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/$USER/hf_cache
export TORCH_HOME=/scratch/$USER/torch_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

IMAGES=${IMAGES:-/datasets/imagenet/val/n01440764/*.JPEG}
TOKS=${TOKS:-$(python -c "from models.adapter import tokenizer_names as n; print(' '.join(n()))")}
MODES=${MODES:-"decoder_only encoder_decoder"}

for t in $TOKS; do
  for m in $MODES; do
    echo "######## $t  $m"
    torchrun --standalone --nnodes=1 --nproc_per_node=gpu tools/smoke_train.py \
      --tokenizer_name "$t" --training_mode "$m" --images "$IMAGES" --steps 10
  done
done
