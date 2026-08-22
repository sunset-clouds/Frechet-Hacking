#!/usr/bin/env bash
#SBATCH --job-name=perceptual_metrics
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=00:19:59
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A3-Extractor-Ablation/perceptual_metrics_%x_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A3-Extractor-Ablation/perceptual_metrics_%x_%j.err

set -euo pipefail

# Usage:
#   sbatch run_perceptual_metrics_one_extractor.sh <extractor_name>

if [[ $# -ne 1 ]]; then
    echo "Usage: sbatch $0 <extractor_name>"
    exit 1
fi

EXTRACTOR="$1"
WORKERS="${SLURM_CPUS_PER_TASK:-24}"

PROJECT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
PYTHON_SCRIPT="tools/compute_perceptual_metrics.py"

ORIGINAL="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/ImageNet_val_center_crop_256"
VANILLA="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/ImageNet_iMF-sdvae_256_sdvae_vanilla"

case "${EXTRACTOR}" in
    Inception-v3)
        FD="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A2-Training-mode-Ablation/ImageNet_iMF-sdvae_256_encoder_decoder_final"
        OUTPUT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/Inception-v3"
        ;;

    CLIP)
        FD="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A3-Extractor-Ablation/ImageNet_iMF-sdvae_256_CLIP_final"
        OUTPUT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/CLIP"
        ;;


    ConvNeXt-v2)
        FD="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A3-Extractor-Ablation/ImageNet_iMF-sdvae_256_ConvNeXt-v2_final"
        OUTPUT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/ConvNeXt-v2"
        ;;

    DINOv2)
        FD="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A3-Extractor-Ablation/ImageNet_iMF-sdvae_256_DINOv2_final"
        OUTPUT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/DINOv2"
        ;;

    MAE)
        FD="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A3-Extractor-Ablation/ImageNet_iMF-sdvae_256_MAE_final"
        OUTPUT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/MAE"
        ;;

    SigLIP2)
        FD="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A3-Extractor-Ablation/ImageNet_iMF-sdvae_256_SigLIP2_final"
        OUTPUT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/SigLIP2"
        ;;

    *)
        echo "Unknown extractor: ${EXTRACTOR}"
        echo "Valid options: Inception-v3, CLIP, ConvNeXt-v2, DINOv2, MAE, SigLIP2"
        exit 1
        ;;
esac

cd "${PROJECT}"
source .venv/bin/activate

echo "============================================================"
echo "Job ID       : ${SLURM_JOB_ID:-N/A}"
echo "Extractor    : ${EXTRACTOR}"
echo "CPUs         : ${SLURM_CPUS_PER_TASK:-N/A}"
echo "Workers      : ${WORKERS}"
echo "Original     : ${ORIGINAL}"
echo "Vanilla      : ${VANILLA}"
echo "FD           : ${FD}"
echo "Output       : ${OUTPUT}"
echo "============================================================"

python "${PYTHON_SCRIPT}" \
    --image-dir "original=${ORIGINAL}" \
    --image-dir "vanilla=${VANILLA}" \
    --image-dir "fd=${FD}" \
    --output-dir "${OUTPUT}" \
    --workers "${WORKERS}"

echo "Finished extractor: ${EXTRACTOR}"