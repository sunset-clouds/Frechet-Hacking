#!/usr/bin/env bash
#SBATCH --job-name=A2_save_reconstructed_image
#SBATCH --account=aip-radu23
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:29:59
#SBATCH --gres=gpu:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A2-Training-mode-Ablation/A2_save_reconstructed_image_%j.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/A2-Training-mode-Ablation/A2_save_reconstructed_image_%j.err

set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
VENV="$ROOT/.venv"

cd "$ROOT"
source "$VENV/bin/activate"

GEN_PYTHON="${GEN_PYTHON:-python}"
FID_PYTHON="${FID_PYTHON:-$ROOT/.venv-fid/bin/python}"

###################################################################
NUM_GPUS="${NUM_GPUS:-2}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-64}"
WORKERS="${WORKERS:-8}"
###################################################################
TRAINING_MODE="${TRAINING_MODE:-encoder_only}"
EXTRACTOR_NAME="${EXTRACTOR_NAME:-SigLIP2}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-final}"

TOKENIZER_NAME="${TOKENIZER_NAME:-iMF-sdvae}"
GENERATOR_NAME="${GENERATOR_NAME:-iMF-B-2}"
FD_LOSS_TYPE="${FD_LOSS_TYPE:-ema}"
FD_WEIGHT="${FD_WEIGHT:-1.0}"
REC_WEIGHT="${REC_WEIGHT:-0.0}"
PERCEPTUAL_WEIGHT="${PERCEPTUAL_WEIGHT:-0.0}"
DISC_WEIGHT="${DISC_WEIGHT:-0.0}"
###################################################################
SCRATCH_ROOT="${SCRATCH_ROOT:-/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SCRATCH_ROOT/checkpoint/A2-Training-mode-Ablation}"
SAVER_DIR="${SAVER_DIR:-$SCRATCH_ROOT/saver/A2-Training-mode-Ablation}"
RECONSTRUCTION_DIR="${RECONSTRUCTION_DIR:-$SCRATCH_ROOT/reconstruction/A2-Training-mode-Ablation}"
CHECKPOINT_STEM="${TOKENIZER_NAME}_${GENERATOR_NAME}_${EXTRACTOR_NAME}_${FD_LOSS_TYPE}_${TRAINING_MODE}_${REC_WEIGHT}_${PERCEPTUAL_WEIGHT}_${DISC_WEIGHT}_${FD_WEIGHT}"
EVAL_CHECKPOINT="${EVAL_CHECKPOINT:-$CHECKPOINT_DIR/checkpoint-${CHECKPOINT_STEM}-${CHECKPOINT_TAG}.pth.tar}"
EVAL_NAME="${EVAL_NAME:-${EXTRACTOR_NAME}_${CHECKPOINT_TAG}_${TRAINING_MODE}}"
###################################################################
SAMPLE_DIR="$RECONSTRUCTION_DIR/ImageNet_${TOKENIZER_NAME}_256_${EVAL_NAME}"
# SAMPLE_NPZ="${SAMPLE_DIR}.npz"
# RESULT_JSON="$SAMPLE_DIR/rfid.json"
###################################################################
SD_VAE_PATH="${SD_VAE_PATH:-$SCRATCH_ROOT/assets/sd-vae-ft-mse}"
FID_REF="${FID_REF:-$SCRATCH_ROOT/assets/openai-fid/VIRTUAL_imagenet256_labeled.npz}"
FID_GRAPH="${FID_GRAPH:-$SCRATCH_ROOT/assets/openai-fid/classify_image_graph_def.pb}"
IMAGENET_ROOT="${IMAGENET_ROOT:-/datasets/imagenet}"


case "$TRAINING_MODE" in
    encoder_only|decoder_only|encoder_decoder|from_scratch) ;;
    *)
        echo "Invalid TRAINING_MODE '$TRAINING_MODE'; expected encoder_only, decoder_only, encoder_decoder, or from_scratch" >&2
        exit 1
        ;;
esac

for value_name in NUM_GPUS NUM_SAMPLES GLOBAL_BATCH_SIZE FID_BATCH_SIZE; do
    value="${!value_name}"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$value_name must be a positive integer, got '$value'" >&2
        exit 1
    fi
done
if [[ ! "$WORKERS" =~ ^[0-9]+$ ]]; then
    echo "WORKERS must be a non-negative integer, got '$WORKERS'" >&2
    exit 1
fi
if (( NUM_SAMPLES < 2 )); then
    echo "NUM_SAMPLES must be at least 2 for FID evaluation" >&2
    exit 1
fi
if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
    echo "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS" >&2
    exit 1
fi
if [[ -z "$EVAL_NAME" || "$EVAL_NAME" == */* ]]; then
    echo "EVAL_NAME must be a non-empty directory name without '/'" >&2
    exit 1
fi

for interpreter in "$GEN_PYTHON" "$FID_PYTHON"; do
    if ! command -v "$interpreter" >/dev/null 2>&1; then
        echo "Python interpreter not found: $interpreter" >&2
        exit 1
    fi
done

for path in \
    "$IMAGENET_ROOT/val" \
    "$SD_VAE_PATH" \
    "$FID_REF" \
    "$FID_GRAPH" \
    "$EVAL_CHECKPOINT"; do
    if [[ ! -e "$path" ]]; then
        echo "Required asset not found: $path" >&2
        exit 1
    fi
done

cd "$ROOT"
echo "EVAL_CHECKPOINT=$EVAL_CHECKPOINT"
echo "SAMPLE_DIR=$SAMPLE_DIR"

# eval_reconstruction.py still needs these four evaluation-only attributes, but
# the current shared config parser no longer defines their command-line flags.
export RFID_EVAL_CHECKPOINT="$EVAL_CHECKPOINT"
export RFID_EVAL_NAME="$EVAL_NAME"
export RFID_RECONSTRUCTION_DIR="$RECONSTRUCTION_DIR"
EVAL_ENTRYPOINT='import os; import config; 
from eval_reconstruction import main_worker; 
args = config.parse_arg(); 
args.reconstruction_dir = os.environ["RFID_RECONSTRUCTION_DIR"];
args.eval_checkpoint = os.environ["RFID_EVAL_CHECKPOINT"]; 
args.eval_name = os.environ["RFID_EVAL_NAME"]; 
main_worker(args)'

echo "Reconstructing $NUM_SAMPLES ImageNet validation images with training_mode=$TRAINING_MODE on $NUM_GPUS GPU(s)..."
"$GEN_PYTHON" -m torch.distributed.run \
    --standalone \
    --nproc_per_node="$NUM_GPUS" \
    -- \
    -c "$EVAL_ENTRYPOINT" \
    --dataset_dir "$IMAGENET_ROOT" \
    --tokenizer_name "$TOKENIZER_NAME" \
    --tokenizer_ckpt_path "$SD_VAE_PATH" \
    --training_mode "$TRAINING_MODE" \
    --saver_dir "$SAVER_DIR" \
    --checkpoint_dir "" \
    --results_dir "" \
    --yaml_dir "" \
    --eval_num_samples "$NUM_SAMPLES" \
    --global_batch_size "$GLOBAL_BATCH_SIZE" \
    --fid_batch_size "$FID_BATCH_SIZE" \
    --workers "$WORKERS"

# if [[ ! -s "$SAMPLE_NPZ" ]]; then
#     echo "Reconstruction finished without the expected NPZ: $SAMPLE_NPZ" >&2
#     exit 1
# fi

# echo "Computing OpenAI rFID/IS..."
# "$FID_PYTHON" -u eval_fid.py \
#     --sample_npz "$SAMPLE_NPZ" \
#     --fid_reference_path "$FID_REF" \
#     --inception_graph_path "$FID_GRAPH" \
#     --fid_batch_size "$FID_BATCH_SIZE" \
#     --metric_name rFID \
#     --output_json "$RESULT_JSON"

# echo "rFID evaluation complete: $RESULT_JSON"
# "$FID_PYTHON" -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1], encoding="utf-8")), indent=2, sort_keys=True))' "$RESULT_JSON"
