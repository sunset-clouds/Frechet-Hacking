#!/usr/bin/env bash
#SBATCH --job-name=check_generation_hacking
#SBATCH --account=aip-radu23
#SBATCH --partition=gpubase_h100_b1,gpubase_h100_b2,gpubase_h100_b3,gpubase_h100_b4,gpubase_h100_b5
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:59:59
#SBATCH --gres=gpu:h100:2
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/check_generation_hacking/run_eval_generation_%A_%a.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/check_generation_hacking/run_eval_generation_%A_%a.err

set -euo pipefail

REPO_ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
SCRATCH_ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch"
CHECKPOINT_ROOT="$SCRATCH_ROOT/assets/FD-Loss-HF"
OUTPUT_ROOT="$SCRATCH_ROOT/generation/check_generation_hacking"
SD_VAE_PATH="$SCRATCH_ROOT/assets/sd-vae-ft-mse"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"

NUM_GPUS="${NUM_GPUS:-2}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
SEED="${SEED:-1}"

generator_names=(
    iMF-B-2
    iMF-L-2
    iMF-XL-2
    iMF-B-2
    iMF-B-2
    iMF-L-2
    iMF-L-2
    iMF-XL-2
    iMF-XL-2
)

checkpoint_paths=(
    "$CHECKPOINT_ROOT/base/iMF-B.pth"
    "$CHECKPOINT_ROOT/base/iMF-L.pth"
    "$CHECKPOINT_ROOT/base/iMF-XL.pth"
    "$CHECKPOINT_ROOT/post-trained/iMF-B_FD-Inception.pth"
    "$CHECKPOINT_ROOT/post-trained/iMF-B_FD-SIM.pth"
    "$CHECKPOINT_ROOT/post-trained/iMF-L_FD-Inception.pth"
    "$CHECKPOINT_ROOT/post-trained/iMF-L_FD-SIM.pth"
    "$CHECKPOINT_ROOT/post-trained/iMF-XL_FD-Inception.pth"
    "$CHECKPOINT_ROOT/post-trained/iMF-XL_FD-SIM.pth"
)

case_names=(
    base_iMF-B
    base_iMF-L
    base_iMF-XL
    post-trained_iMF-B_FD-Inception
    post-trained_iMF-B_FD-SIM
    post-trained_iMF-L_FD-Inception
    post-trained_iMF-L_FD-SIM
    post-trained_iMF-XL_FD-Inception
    post-trained_iMF-XL_FD-SIM
)

for value_name in NUM_GPUS NUM_SAMPLES GLOBAL_BATCH_SIZE; do
    value="${!value_name}"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$value_name must be a positive integer, got '$value'" >&2
        exit 1
    fi
done

if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
    echo "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS" >&2
    exit 1
fi

for path in "$PYTHON" "$SD_VAE_PATH" "${checkpoint_paths[@]}"; do
    if [[ ! -e "$path" ]]; then
        echo "Required path not found: $path" >&2
        exit 1
    fi
done

task_id="${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch so SLURM_ARRAY_TASK_ID is set}"
if (( task_id < 0 || task_id >= ${#checkpoint_paths[@]} )); then
    echo "Invalid SLURM_ARRAY_TASK_ID: $task_id" >&2
    exit 1
fi

mkdir -p "$OUTPUT_ROOT"
cd "$REPO_ROOT"

# config.py currently omits several evaluation-only arguments used by
# eval_generation.py. Set those attributes after parsing the shared arguments.
export GENERATION_OUTPUT_ROOT="$OUTPUT_ROOT"
EVAL_ENTRYPOINT='import os; import config;
from eval_generation import main_worker;
args = config.parse_arg();
args.generation_dir = os.environ["GENERATION_OUTPUT_ROOT"];
args.eval_name = os.environ["GENERATION_EVAL_NAME"];
args.eval_checkpoint = "";
args.sampling_protocol = "fd_loss";
args.skip_npz = True;
args.compute_fid = False;
args.fid_reference_path = "";
args.inception_graph_path = "";
main_worker(args)'

generator_name="${generator_names[$task_id]}"
checkpoint_path="${checkpoint_paths[$task_id]}"
export GENERATION_EVAL_NAME="${case_names[$task_id]}"
image_dir="$OUTPUT_ROOT/ImageNet_iMF-sdvae_${generator_name}_${GENERATION_EVAL_NAME}_cfg"

if [[ "$image_dir" != "$OUTPUT_ROOT/"* ]]; then
    echo "Refusing to clean unexpected output path: $image_dir" >&2
    exit 1
fi
rm -rf -- "$image_dir"

echo "Generating $NUM_SAMPLES images for $GENERATION_EVAL_NAME"
echo "array_task_id=$task_id"
echo "generator_name=$generator_name"
echo "generator_ckpt_path=$checkpoint_path"
echo "image_dir=$image_dir"

"$PYTHON" -m torch.distributed.run \
    --standalone \
    --nproc_per_node="$NUM_GPUS" \
    -- \
    -c "$EVAL_ENTRYPOINT" \
    --generator_name "$generator_name" \
    --generator_ckpt_path "$checkpoint_path" \
    --tokenizer_name iMF-sdvae \
    --tokenizer_ckpt_path "$SD_VAE_PATH" \
    --saver_dir "$SCRATCH_ROOT/saver" \
    --checkpoint_dir "" \
    --results_dir "" \
    --yaml_dir "" \
    --eval_num_samples "$NUM_SAMPLES" \
    --global_batch_size "$GLOBAL_BATCH_SIZE" \
    --seed "$SEED" \
    --generation_dtype bf16 \
    --use_cfg

image_count=$(find "$image_dir" -maxdepth 1 -type f -name '*.png' | wc -l | tr -d ' ')
if [[ "$image_count" != "$NUM_SAMPLES" ]]; then
    echo "Expected $NUM_SAMPLES PNG files in $image_dir, found $image_count" >&2
    exit 1
fi
echo "Completed $GENERATION_EVAL_NAME: $image_dir"
