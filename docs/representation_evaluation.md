# gFID 6 Representation Extractor Evaluation

This document defines the multi-representation evaluator used for
Grounded-Frechet-Loss experiments. As a protocol validation, it also reproduces
the released iMF-XL FD-Inception and FD-SIM results reported in Table F.7 of
*Representation Frechet Loss for Visual Generation*.

This is an evaluation-only pipeline. It does not implement FD-Loss training and
does not modify `main.py` or `models/losses.py`.

## 1. What The Pipeline Measures

For one flat directory containing 50,000 generated ImageNet-256 images,
`eval_representations.py` reports:

| Output column | Feature space |
|---|---|
| `Incep.` | TensorFlow-compatible Inception-v3 pool features |
| `ConvNeXt` | ConvNeXt-v2 |
| `DINOv2` | DINOv2-L class token |
| `MAE` | MAE-L class token |
| `SigLIP` | SigLIP2 class token |
| `CLIP` | OpenAI CLIP-L class token |
| `FID` | same value as `Incep.` in the paper protocol |
| `IS` | logits from the same Inception-v3 forward pass |

The six FD values use the reference statistics released by the FD-Loss authors.
They do not use `VIRTUAL_imagenet256_labeled.npz`; that file belongs to the
separate legacy OpenAI TensorFlow gFID pipeline.

Expected released-checkpoint rows are:

| Checkpoint | Result | Incep. | ConvNeXt | DINOv2 | MAE | SigLIP | CLIP | FID | IS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iMF-XL FD-Inception | Paper | 0.72 | 59.13 | 64.46 | 0.18 | 7.36 | 76.46 | 0.72 | 295.0 |
| iMF-XL FD-Inception | Reproduced | 0.7232 | 58.1324 | 64.2228 | 0.1792 | 7.4137 | 77.6962 | 0.7232 | 295.63 |
| iMF-XL FD-SIM | Paper | 0.76 | 39.35 | 33.71 | 0.04 | 2.20 | 36.63 | 0.76 | 301.3 |
| iMF-XL FD-SIM | Reproduced | 0.7699 | 38.6449 | 33.8834 | 0.0443 | 2.2065 | 37.8099 | 0.7699 | 305.45 |

Small floating-point differences are possible. Do not compare a smoke run with
these 50,000-image values.

## 2. Stable Interface

The stable interface between generation and metrics is a flat PNG directory:

```text
generated_images/
  000000.png
  000001.png
  ...
  049999.png
```

Every image must be RGB, `256x256`, and encoded as uint8. The folder evaluator
does not load a generator or decoder checkpoint. Consequently, released FD-Loss
checkpoints and future Grounded checkpoints use exactly the same metric code.

## 3. Environment

Use Python 3.10 or 3.11. Install PyTorch and torchvision for the machine's CUDA
version first, then install the evaluation dependencies:

```bash
cd /path/to/Grounded-Frechet-Loss
export REPO_ROOT="$PWD"
python -m venv "$REPO_ROOT/.venv"
source "$REPO_ROOT/.venv/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-eval.txt
```

Use the CUDA wheel index appropriate for the installed driver if CUDA 12.4 is
not available.

The generation step also needs a local Diffusers copy of
`stabilityai/sd-vae-ft-mse`. Set its location before running:

```bash
export SD_VAE_PATH="$REPO_ROOT/assets/sd-vae-ft-mse"
```

ImageNet is not required for released-checkpoint evaluation.

## 4. Prepare Evaluation Assets

Run this once on a login node with internet access:

```bash
cd /path/to/Grounded-Frechet-Loss
export REPO_ROOT="$PWD"
export PYTHON="$REPO_ROOT/.venv/bin/python"
export CACHE_ROOT="$REPO_ROOT/assets"
bash scripts/download_representation_eval_assets.sh
```

This command downloads the released reference-statistics bundle, extracts the
six statistics files, and caches the six extractor weights. These are the only
assets needed to evaluate an existing image folder.

To validate the pipeline with the two released iMF-XL checkpoints, also run:

```bash
bash scripts/download_released_imf_xl_assets.sh
```

Asset responsibilities are deliberately separate:

| Script | Required for |
|---|---|
| `download_representation_eval_assets.sh` | every multi-representation evaluation |
| `download_released_imf_xl_assets.sh` | released iMF-XL protocol validation only |

Future Grounded checkpoints do not require the released iMF-XL checkpoints.

The preparation scripts load all six extractors once on the login node so their
`timm`, Hugging Face, and Torch Hub weights are present in `HF_HOME`, `TORCH_HOME`, and
`XDG_CACHE_HOME` before a compute job starts. The download wrapper derives these
paths from `CACHE_ROOT`. Once the preparation command succeeds, compute jobs
can run in offline mode with the same cache variables.

The evaluator source is fully contained in this repository. In particular,
`models/FDloss/inception.py` contains the compatible Inception implementation,
with its FD-Loss source commit recorded in the module and full MIT attribution
in `models/FDloss/NOTICE.md`. No
FD-Loss checkout or `third_party` source directory is needed at runtime.

Before submitting a job, verify the assets:

```bash
test -f checkpoints/post-trained/iMF-XL_FD-Inception.pth
test -f checkpoints/post-trained/iMF-XL_FD-SIM.pth
test -f data/fid_stats/guided_diffusion_stats.npz
test -f models/FDloss/inception.py
```

## 5. Smoke Test

A smoke test checks checkpoint loading, SD-VAE decoding, all six extractors, and
CSV/JSON writing. Its FD and IS values are not reportable.

```bash
cd /path/to/Grounded-Frechet-Loss
export REPO_ROOT="$PWD"
export PYTHON="$REPO_ROOT/.venv/bin/python"
export CACHE_ROOT="$REPO_ROOT/assets"
export SD_VAE_PATH="$REPO_ROOT/assets/sd-vae-ft-mse"

NUM_GPUS=1 NUM_SAMPLES=500 GLOBAL_BATCH_SIZE=32 \
  bash scripts/evaluate_released_imf_xl.sh
```

The log must show all six extractor names and finish with paths to one JSON and
one CSV file for each checkpoint. Also confirm that each generated folder
contains 500 PNG files.

## 6. Full Released-Checkpoint Runs

Run both official rows with four local GPU processes:

```bash
cd /path/to/Grounded-Frechet-Loss
export REPO_ROOT="$PWD"
export PYTHON="$REPO_ROOT/.venv/bin/python"
export CACHE_ROOT="$REPO_ROOT/assets"
export SD_VAE_PATH="$REPO_ROOT/assets/sd-vae-ft-mse"
export NUM_GPUS=4
export NUM_SAMPLES=50000
export GLOBAL_BATCH_SIZE=256
export SEED=1

bash scripts/evaluate_released_imf_xl.sh
```

The generation protocol is fixed in `scripts/generate_released_imf_xl.sh`:

| Setting | Value |
|---|---:|
| Model | iMF-XL |
| NFE | 1 |
| CFG | 8.0 |
| CFG interval | `[0.42, 0.62]` |
| Images | 50,000 |
| Classes | 1,000, repeated uniformly |
| Seed | 1 |
| Generation dtype | bf16 autocast |

The script explicitly selects `--sampling_protocol fd_loss`, which uses the
same rank-local CUDA RNG stream and contiguous rank sharding as the released
evaluator. The repository's older `indexed` gFID protocol remains available for
world-size-independent per-image seeds, but it is not used for these two rows.
Images are saved with the released evaluator's `round(x * 255)` conversion.

The released protocol uses rank-local CUDA random-number streams. Changing
`NUM_GPUS` changes the sample set and can cause small metric differences. For a
close comparison with the reproduced rows in Section 1, use four processes,
seed 1, and global batch 256. The GPU model is not part of the protocol; reduce
the global batch size if needed while keeping it divisible by `NUM_GPUS`.

Output locations default to:

```text
$REPO_ROOT/outputs/released_imf_xl_eval/
$REPO_ROOT/results/representation_eval/
```

Each result JSON records the image count and absolute image directory. Preserve
the PNG directory until the row has been checked. The evaluator can be rerun
without regenerating images. Each generated folder also contains
`generation_manifest.json` with the checkpoint paths, SD-VAE path, CFG flag,
NFE, RNG protocol, dtype, seed, sample count, and world size.

## 7. Rerun Metrics Without Generation

To evaluate an existing folder:

```bash
cd /path/to/Grounded-Frechet-Loss
export REPO_ROOT="$PWD"
export PYTHON="$REPO_ROOT/.venv/bin/python"
export NUM_GPUS=4
export IMAGE_DIR=/path/to/my_50k_images
export RUN_NAME=my_checkpoint
bash scripts/eval_representations.sh
```

This is the command future experiments should reuse. Generation code may change;
the evaluator and reference statistics must not.

For a non-50k diagnostic folder, explicitly identify it as a smoke run:

```bash
IMAGE_DIR=/path/to/smoke_images \
EXPECTED_SAMPLES=500 \
SMOKE=1 \
RUN_NAME=smoke_only \
bash scripts/eval_representations.sh
```

Never place a smoke result in a paper table.

## 8. Evaluate A Future Grounded Checkpoint

First generate images using the existing project generator. For an adapted
SD-VAE decoder, set `EVAL_CHECKPOINT`; for a generator checkpoint, set
`IMF_CKPT` to that checkpoint:

```bash
export GEN_PYTHON="$REPO_ROOT/.venv/bin/python"
export FID_PYTHON="$REPO_ROOT/.venv-fid/bin/python"
export IMF_CKPT=/path/to/imf-xl-generator.pth
export EVAL_CHECKPOINT=/path/to/adapted-decoder.pth.tar
export SD_VAE_PATH=/path/to/sd-vae-ft-mse
export FID_REF=/path/to/VIRTUAL_imagenet256_labeled.npz
export FID_GRAPH=/path/to/classify_image_graph_def.pb
export GENERATOR_NAME=iMF-XL-2
export TOKENIZER_NAME=iMF-sdvae
export USE_CFG=1
export NUM_GPUS=4
export NUM_SAMPLES=50000
export GLOBAL_BATCH_SIZE=256
export EVAL_NAME=my_experiment
export OUTPUT_ROOT="$REPO_ROOT/outputs/my_experiment"
bash scripts/eval_gfid_multigpu.sh

export IMAGE_DIR="$OUTPUT_ROOT/ImageNet_${TOKENIZER_NAME}_${GENERATOR_NAME}_${EVAL_NAME}_cfg"
export RUN_NAME="$EVAL_NAME"
export PYTHON="$GEN_PYTHON"
bash scripts/eval_representations.sh
```

The first wrapper generates one image set and runs the legacy OpenAI evaluator;
the second command evaluates the same PNGs in all six representation spaces.
For a different iMF scale, change `GENERATOR_NAME` and `IMF_CKPT` together. Do
not compare methods if their CFG, NFE, class schedule, number of images, or
decoder differs.

## 9. Scheduler Example

The shell entrypoints are scheduler-independent. A single-node Slurm wrapper
can request four GPUs and call the same script once:

```bash
#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4

set -euo pipefail
cd /path/to/Grounded-Frechet-Loss
export REPO_ROOT="$PWD"
export PYTHON="$REPO_ROOT/.venv/bin/python"
export CACHE_ROOT=/path/to/persistent/cache
export SD_VAE_PATH=/path/to/sd-vae-ft-mse
export NUM_GPUS=4
export NUM_SAMPLES=50000
export GLOBAL_BATCH_SIZE=256
export SEED=1

bash scripts/evaluate_released_imf_xl.sh
```

GPU resource syntax, accounts, partitions, memory, wall time, and module setup
vary by site. Submit from a filesystem permitted by the local scheduler. Do not
launch one copy of the wrapper per GPU; `torchrun` creates the local processes.

## 10. Result Acceptance Checklist

Before reporting a multi-representation result, record and verify:

- exactly 50,000 PNG files, all RGB `256x256`;
- 1,000 class labels repeated uniformly during generation;
- checkpoint path and SHA256;
- SD-VAE path and SHA256 or model revision;
- CFG `8.0`, interval `[0.42, 0.62]`, and NFE `1` for released iMF-XL;
- upstream FD-Loss commit recorded in `models/FDloss/inception.py`;
- Grounded-Frechet-Loss Git commit and clean/dirty status;
- scheduler job ID if applicable, GPU model, world size, and per-GPU batch size;
- JSON and CSV agree and contain all six raw FD columns plus FID and IS.

If FID is far from the expected released value, check checkpoint routing,
SD-VAE normalization, image count, CFG, and the Inception reference statistics
before changing evaluator code.
