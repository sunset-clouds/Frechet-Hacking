#!/usr/bin/env bash
#SBATCH --job-name=perceptual_metrics
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=02:59:59
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A2-Training-mode-Ablation/perceptual_metrics_%x_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A2-Training-mode-Ablation/perceptual_metrics_%x_%j.err

set -euo pipefail

# Usage:
#   sbatch scripts/compute_perceptual_metrics.sh <extractor_name>

if [[ $# -ne 1 ]]; then
    echo "Usage: sbatch $0 <extractor_name>"
    exit 1
fi

EXTRACTOR="$1"
WORKERS="${SLURM_CPUS_PER_TASK:-24}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-50000}"

PROJECT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
PYTHON_SCRIPT="tools/compute_perceptual_metrics.py"
SCRATCH_ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch"
IMAGE_ROOT="$SCRATCH_ROOT/reconstruction/A2-Training-mode-Ablation"
OUTPUT_ROOT="$SCRATCH_ROOT/saver/A2-Training-mode-Ablation/reconstruction/perceptual_metrics"

case "${EXTRACTOR}" in
    Inception-v3|CLIP|DINOv2|MAE) ENCODER_DECODER_TAG="final" ;;
    ConvNeXt-v2) ENCODER_DECODER_TAG="3" ;;
    SigLIP2) ENCODER_DECODER_TAG="4" ;;

    *)
        echo "Unknown extractor: ${EXTRACTOR}"
        echo "Valid options: Inception-v3, CLIP, ConvNeXt-v2, DINOv2, MAE, SigLIP2"
        exit 1
        ;;
esac

ENCODER_ONLY="$IMAGE_ROOT/ImageNet_iMF-sdvae_256_${EXTRACTOR}_final_encoder_only"
ENCODER_DECODER="$IMAGE_ROOT/ImageNet_iMF-sdvae_256_${EXTRACTOR}_${ENCODER_DECODER_TAG}_encoder_decoder"
OUTPUT="$OUTPUT_ROOT/$EXTRACTOR"

for image_dir in "$ENCODER_ONLY" "$ENCODER_DECODER"; do
    if [[ ! -d "$image_dir" ]]; then
        echo "Image directory not found: $image_dir" >&2
        exit 1
    fi
    image_count=$(find "$image_dir" -maxdepth 1 -type f -name '*.png' | wc -l)
    if [[ "$image_count" -ne "$EXPECTED_IMAGES" ]]; then
        echo "Expected $EXPECTED_IMAGES PNGs in $image_dir, found $image_count" >&2
        exit 1
    fi
done

cd "${PROJECT}"
source .venv/bin/activate

echo "============================================================"
echo "Job ID       : ${SLURM_JOB_ID:-N/A}"
echo "Extractor    : ${EXTRACTOR}"
echo "CPUs         : ${SLURM_CPUS_PER_TASK:-N/A}"
echo "Workers      : ${WORKERS}"
echo "Encoder only : ${ENCODER_ONLY}"
echo "Encoder+dec. : ${ENCODER_DECODER}"
echo "Output       : ${OUTPUT}"
echo "============================================================"

python "${PYTHON_SCRIPT}" \
    --image-dir "encoder_only=${ENCODER_ONLY}" \
    --image-dir "encoder_decoder=${ENCODER_DECODER}" \
    --output-dir "${OUTPUT}" \
    --workers "${WORKERS}"

echo "Finished extractor: ${EXTRACTOR}"