#!/usr/bin/env bash
#SBATCH --job-name=gfl_gfid_smoke
#SBATCH --account=aip-rudner
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=/scratch/wenjie03/iclr2026/slurm_logs/gfl_gfid_smoke_%j.out
#SBATCH --error=/scratch/wenjie03/iclr2026/slurm_logs/gfl_gfid_smoke_%j.err

set -euo pipefail

ROOT=/scratch/wenjie03/iclr2026
CODE=$ROOT/Grounded-Frechet-Loss-smoke
GEN_PY=$ROOT/venvs/latent-prior-gan/bin/python
FID_PY=$ROOT/venvs/gfl-fid/bin/python
IMF_CKPT=$ROOT/assets/imf_official/official-pytorch/iMF-B-2.pt
VAE_PATH=$ROOT/assets/sd-vae-ft-mse
FID_REF=$ROOT/IMF-GAP_V1/metric/VIRTUAL_imagenet256_labeled.npz
FID_GRAPH=$ROOT/assets/openai-fid/classify_image_graph_def.pb
RUN_NAME=smoke500_${SLURM_JOB_ID}
GEN_ROOT=$ROOT/outputs/grounded_frechet_loss_smoke
SAMPLE_DIR=$GEN_ROOT/ImageNet_iMF-sdvae_iMF-B-2_${RUN_NAME}_no_cfg
SAMPLE_NPZ=${SAMPLE_DIR}.npz
RESULT_JSON=$SAMPLE_DIR/gfid_no_cfg.json

export PYTHONPATH=$CODE/.deps:$CODE
export HF_HOME=$ROOT/hf_cache
export TRANSFORMERS_CACHE=$ROOT/hf_cache
export TORCH_HOME=$ROOT/torch_cache
export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export OPENAI_INCEPTION_GRAPH=$FID_GRAPH
export TMPDIR=$ROOT/tmp/gfl_smoke_${SLURM_JOB_ID}
mkdir -p "$GEN_ROOT" "$TMPDIR"

cd "$CODE"
echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"$GEN_PY" scripts/verify_converted_imf.py \
  --checkpoint "$IMF_CKPT" \
  --model_type iMF-B-2 \
  --device cuda

"$GEN_PY" -u eval_generation.py \
  --generator_name iMF-B-2 \
  --generator_ckpt_path "$IMF_CKPT" \
  --tokenizer_name iMF-sdvae \
  --tokenizer_ckpt_path "$VAE_PATH" \
  --generation_dir "$GEN_ROOT" \
  --eval_name "$RUN_NAME" \
  --eval_num_samples 500 \
  --global_batch_size 16 \
  --workers 4

"$GEN_PY" - "$SAMPLE_NPZ" <<'PY'
import sys
import numpy as np

path = sys.argv[1]
with np.load(path) as data:
    images = data["arr_0"]
    labels = data["arr_1"]
    assert images.shape == (500, 256, 256, 3), images.shape
    assert images.dtype == np.uint8, images.dtype
    assert labels.shape == (500,), labels.shape
    assert labels.dtype == np.int64, labels.dtype
    print(
        f"NPZ contract OK: shape={images.shape} dtype={images.dtype} "
        f"range=[{images.min()}, {images.max()}] labels=[{labels.min()}, {labels.max()}]"
    )
PY

"$FID_PY" -u eval_fid.py \
  --sample_npz "$SAMPLE_NPZ" \
  --fid_reference_path "$FID_REF" \
  --inception_graph_path "$FID_GRAPH" \
  --fid_batch_size 50 \
  --metric_name gFID \
  --output_json "$RESULT_JSON"

echo "RESULT $RESULT_JSON"
cat "$RESULT_JSON"
echo "END $(date -Is)"
