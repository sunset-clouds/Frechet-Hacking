# Grounded-Frechet-Loss

This repository post-trains an image tokenizer/decoder with reconstruction,
perceptual, adversarial, and differentiable Frechet-distance losses. It also
contains evaluation pipelines for:

- **gFID**: noise -> iMF generator -> SD-VAE decoder -> generated images.
- **rFID**: ImageNet validation image -> SD-VAE encoder/decoder -> reconstruction.

Both FID pipelines use OpenAI's TensorFlow Inception graph and
`VIRTUAL_imagenet256_labeled.npz`.

The repository also provides a self-contained multi-representation evaluator.
It reports Inception, ConvNeXt, DINOv2, MAE, SigLIP, and CLIP Frechet distances,
plus FID and IS. The released iMF-XL FD-Inception and FD-SIM checkpoints are used
to validate the protocol before applying it to project checkpoints. See
[docs/representation_evaluation.md](docs/representation_evaluation.md).

## 1. What You Need

The minimum assets depend on the task:

| Task | iMF checkpoint | SD-VAE | OpenAI FID assets | ImageNet |
|---|---:|---:|---:|---:|
| Verify iMF conversion | yes | no | no | no |
| Generate images | yes | yes | no | no |
| gFID | yes | yes | yes | no |
| rFID | no | yes | yes | validation split |
| Multi-representation FD | only when generating | only when generating | separate FD-Loss statistics | no |
| Decoder post-training | no | yes | optional | train + validation splits |

Use Python 3.10 or 3.11 and a CUDA-capable GPU. CPU-only FID evaluation works,
but image generation and the current training entrypoint require CUDA.

## 2. Recommended Directory Layout

Large files are ignored by Git. A convenient layout is:

```text
Grounded-Frechet-Loss/
├── assets/
│   ├── imf/official-pytorch/iMF-B-2.pt
│   ├── sd-vae-ft-mse/
│   │   ├── config.json
│   │   └── diffusion_pytorch_model.safetensors
│   ├── hf_cache/
│   ├── torch_cache/
│   └── openai-fid/
│       ├── classify_image_graph_def.pb
│       └── VIRTUAL_imagenet256_labeled.npz
├── checkpoints/post-trained/
│   ├── iMF-XL_FD-Inception.pth
│   └── iMF-XL_FD-SIM.pth
├── data/fid_stats/
├── datasets/
│   └── ImageNet/
│       ├── train/n01440764/*.JPEG
│       └── val/n01440764/*.JPEG
├── outputs/
└── ...
```

Set paths once after cloning:

```bash
export REPO_ROOT="$PWD"
export ASSET_ROOT="$REPO_ROOT/assets"
export IMAGENET_ROOT="$REPO_ROOT/datasets/ImageNet"
export IMF_CKPT="$ASSET_ROOT/imf/official-pytorch/iMF-B-2.pt"
export SD_VAE_PATH="$ASSET_ROOT/sd-vae-ft-mse"
export FID_REF="$ASSET_ROOT/openai-fid/VIRTUAL_imagenet256_labeled.npz"
export FID_GRAPH="$ASSET_ROOT/openai-fid/classify_image_graph_def.pb"
```

On a cluster, place `assets`, `datasets`, and `outputs` on project or scratch
storage rather than in a small home directory.

## 3. Install Environments

Use either **uv** (recommended) or Conda. Keep generation and TensorFlow FID in
separate environments: the generated NPZ is the interface between them.

### Option A: uv (recommended)

Install uv by following <https://docs.astral.sh/uv/getting-started/installation/>,
then create the PyTorch generation/evaluation environment:

```bash
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate

# Example only: select the CUDA wheel index appropriate for the machine.
uv pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-eval.txt
```

Create an isolated OpenAI FID environment:

```bash
uv venv --python 3.11 .venv-fid
source .venv-fid/bin/activate
uv pip install -r requirements-fid.txt
python -c 'import tensorflow as tf; print(tf.__version__)'
```

On macOS or a CPU-only machine, omit the CUDA PyTorch index and run
`uv pip install torch torchvision`. Image generation in this repository still
requires a CUDA machine.

### Option B: Conda

Create the PyTorch environment. Adjust `pytorch-cuda` to a version supported by
the machine and verify the current command at
<https://pytorch.org/get-started/locally/>:

```bash
conda create -n grounded-frechet python=3.11 -y
conda activate grounded-frechet
conda install pytorch torchvision pytorch-cuda=12.4 \
  -c pytorch -c nvidia -y
python -m pip install -r requirements-eval.txt
```

Create a separate TensorFlow FID environment:

```bash
conda create -n grounded-frechet-fid python=3.11 -y
conda activate grounded-frechet-fid
python -m pip install -r requirements-fid.txt
python -c 'import tensorflow as tf; print(tf.__version__)'
```

Do not install packages into Conda `base`. On clusters, create environments on
project or scratch storage if the home-directory quota is small.

### Verify the PyTorch environment

Verify the environment before downloading large assets:

```bash
python - <<'PY'
import torch, diffusers, ruamel.yaml
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("diffusers:", diffusers.__version__)
PY
```

TensorFlow may constrain NumPy differently from the PyTorch environment. A
single environment can work, but do not downgrade or upgrade NumPy in a
working training environment just to add TensorFlow. The two-environment setup
above keeps the legacy TensorFlow evaluator isolated from the PyTorch pipeline.

## 4. Download Assets

### iMF PyTorch checkpoint (recommended)

The checkpoint used by the tested pipeline is hosted at
<https://huggingface.co/wenjieshu/iMF-GAR-checkpoints>. Download only the model
you need:

```bash
# uv: source .venv/bin/activate
# Conda: conda activate grounded-frechet
mkdir -p "$ASSET_ROOT/imf"
hf download wenjieshu/iMF-GAR-checkpoints \
  official-pytorch/iMF-B-2.pt \
  --local-dir "$ASSET_ROOT/imf"
```

The resulting file is:

```text
assets/imf/official-pytorch/iMF-B-2.pt
```

Despite the `official-pytorch` directory name, this `.pt` uses the converted
checkpoint schema (`model_type`, `state_dict`, `config`) and is loaded by
`ConvertedImfWrapper`. Do not rename it to `.pth`.

Check the file before running a large job:

```bash
python - "$IMF_CKPT" <<'PY'
import sys, torch
p = sys.argv[1]
x = torch.load(p, map_location="cpu")
assert set(("model_type", "state_dict")) <= set(x), x.keys()
print(x["model_type"], len(x["state_dict"]), "state-dict entries")
PY

python scripts/verify_converted_imf.py \
  --checkpoint "$IMF_CKPT" \
  --model_type iMF-B-2 \
  --device cuda
```

The verifier checks strict parameter loading, output shape, finite values, and
deterministic per-sample seeds.

### SD-VAE

Download `stabilityai/sd-vae-ft-mse` into a complete local Diffusers directory:

```bash
# uv: source .venv/bin/activate
# Conda: conda activate grounded-frechet
hf download stabilityai/sd-vae-ft-mse \
  --local-dir "$SD_VAE_PATH"
```

Verify it independently:

```bash
python - "$SD_VAE_PATH" <<'PY'
import sys
from diffusers import AutoencoderKL
vae = AutoencoderKL.from_pretrained(sys.argv[1], local_files_only=True)
print("Loaded SD-VAE with latent channels:", vae.config.latent_channels)
PY
```

Do not pass a Hugging Face cache parent such as `models--stabilityai--...`.
Pass either the downloaded directory shown above or its concrete snapshot
directory containing `config.json` and model weights.

### OpenAI ImageNet reference and Inception graph

These are two different files and both are required for OpenAI-style FID:

```bash
mkdir -p "$ASSET_ROOT/openai-fid"

curl -L --fail --retry 5 -o "$FID_REF" \
  https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz

curl -L --fail --retry 5 -o "$FID_GRAPH" \
  https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb
```

Expected approximate sizes are 2.0 GB for the reference NPZ and 92 MB for the
graph. Reject tiny files: proxies and expired authentication sometimes save an
HTML error page under the expected filename.

```bash
ls -lh "$FID_REF" "$FID_GRAPH"
python - "$FID_REF" "$FID_GRAPH" <<'PY'
import os, sys, numpy as np
ref, graph = sys.argv[1:]
assert os.path.getsize(ref) > 1_000_000_000, "reference NPZ is too small"
assert os.path.getsize(graph) > 50_000_000, "Inception graph is too small"
with np.load(ref) as x:
    print("reference keys:", x.files)
PY
```

Do not substitute `imagenet_256_fid_stats.npz`, clean-fid statistics, or a JAX
Inception pickle when comparing numbers from this pipeline. FID values are only
comparable when preprocessing, Inception implementation, and reference stats
all match.

### ImageNet

ImageNet is licensed and is not redistributed by this repository. Obtain
ILSVRC2012 through the official ImageNet access process or your institution's
shared dataset. Arrange both splits as torchvision `ImageFolder` directories:

```text
$IMAGENET_ROOT/train/<1000 WordNet class directories>/*.JPEG
$IMAGENET_ROOT/val/<1000 WordNet class directories>/*.JPEG
```

The original validation archive is flat. It must be reorganized into WordNet
synset directories using the official validation labels before `ImageFolder`
can load it. Do not create numeric class names unless they preserve the official
0-999 class ordering; training uses the `ImageFolder` class index as the label.

Validate the layout:

```bash
# uv: source .venv/bin/activate
# Conda: conda activate grounded-frechet
python - "$IMAGENET_ROOT" <<'PY'
import os, sys
from torchvision.datasets import ImageFolder
root = sys.argv[1]
for split, expected in (("train", 1_281_167), ("val", 50_000)):
    path = os.path.join(root, split)
    if os.path.isdir(path):
        ds = ImageFolder(path)
        print(split, "images=", len(ds), "classes=", len(ds.classes))
        assert len(ds.classes) == 1000
        assert len(ds) == expected
PY
```

gFID does not read ImageNet images. ImageNet validation images are needed for
rFID, and both train and validation splits are needed for post-training.

## 5. Run a 500-Image gFID Smoke Test

Use the PyTorch environment to generate and package images:

```bash
# uv: source .venv/bin/activate
# Conda: conda activate grounded-frechet
python eval_generation.py \
  --generator_name iMF-B-2 \
  --generator_ckpt_path "$IMF_CKPT" \
  --tokenizer_name iMF-sdvae \
  --tokenizer_ckpt_path "$SD_VAE_PATH" \
  --generation_dir "$REPO_ROOT/outputs/generation" \
  --eval_name smoke500 \
  --eval_num_samples 500 \
  --global_batch_size 16 \
  --workers 4
```

The command prints the exact generated NPZ path. With the values above it is:

```bash
export SAMPLE_NPZ="$REPO_ROOT/outputs/generation/ImageNet_iMF-sdvae_iMF-B-2_smoke500_no_cfg.npz"
```

Run FID from the TensorFlow environment:

```bash
# uv: source .venv-fid/bin/activate
# Conda: conda activate grounded-frechet-fid
python eval_fid.py \
  --sample_npz "$SAMPLE_NPZ" \
  --fid_reference_path "$FID_REF" \
  --inception_graph_path "$FID_GRAPH" \
  --fid_batch_size 50 \
  --metric_name gFID \
  --output_json "$REPO_ROOT/outputs/generation/gfid_smoke500.json"
```

A 500-image FID is a pipeline smoke test, not a reportable metric. This smoke
uses labels 0-499 once each. Official ImageNet gFID uses 50,000 images with 50
samples from each of 1,000 classes. Do not run FID on only a handful of images:
the 2048-dimensional sample covariance becomes extremely rank-deficient, and
the matrix square root can be slow while producing a meaningless number.

## 6. Run Official 50k gFID

The recommended multi-GPU entrypoint is `scripts/eval_gfid_multigpu.sh`. It
runs distributed generation, verifies the resulting NPZ exists, and then uses
the TensorFlow environment to compute OpenAI gFID/IS.

For uv environments:

```bash
export GEN_PYTHON="$REPO_ROOT/.venv/bin/python"
export FID_PYTHON="$REPO_ROOT/.venv-fid/bin/python"
export NUM_GPUS=4
export NUM_SAMPLES=50000
export GLOBAL_BATCH_SIZE=256
export EVAL_NAME=official50k

bash scripts/eval_gfid_multigpu.sh
```

For Conda environments, obtain the Python paths once and pass them explicitly:

```bash
export GEN_PYTHON="$(conda run -n grounded-frechet python -c 'import sys; print(sys.executable)')"
export FID_PYTHON="$(conda run -n grounded-frechet-fid python -c 'import sys; print(sys.executable)')"
bash scripts/eval_gfid_multigpu.sh
```

The asset variables from Section 2 (`IMF_CKPT`, `SD_VAE_PATH`, `FID_REF`, and
`FID_GRAPH`) must be exported first. Set `USE_CFG=1` for CFG evaluation and use
a different `EVAL_NAME`. `GLOBAL_BATCH_SIZE` must be divisible by `NUM_GPUS`.

Before a long run, use the same multi-GPU script for a short smoke:

```bash
NUM_GPUS=2 NUM_SAMPLES=500 GLOBAL_BATCH_SIZE=32 EVAL_NAME=smoke500 \
  bash scripts/eval_gfid_multigpu.sh
```

Each rank writes a disjoint global-index shard. Rank 0 packs exactly the
requested number of images; FID is computed only after all ranks finish.

## 7. Validate Multi-Representation FD

The multi-representation evaluator reports raw Frechet distances in Inception,
ConvNeXt, DINOv2, MAE, SigLIP, and CLIP feature spaces, together with FID and
IS. It is self-contained in this repository and does not require an external
FD-Loss checkout.

This protocol uses the reference statistics released with FD-Loss. It does
**not** use the OpenAI `VIRTUAL_imagenet256_labeled.npz` file from Sections 5
and 6. Keep the two evaluation protocols separate when comparing results.

### Prepare the assets

Use the PyTorch environment and choose a persistent cache location:

```bash
export REPO_ROOT="$PWD"
export PYTHON="$REPO_ROOT/.venv/bin/python"  # or a Conda Python executable
export CACHE_ROOT="$REPO_ROOT/assets"
export SD_VAE_PATH="$REPO_ROOT/assets/sd-vae-ft-mse"

bash scripts/download_representation_eval_assets.sh
bash scripts/download_released_imf_xl_assets.sh
```

The first script downloads the six reference-statistics files and caches all
feature extractors. The second downloads the released `iMF-XL_FD-Inception`
and `iMF-XL_FD-SIM` checkpoints used to validate the protocol. ImageNet is not
needed for this evaluation.

### Run a smoke test

The following command generates and evaluates 500 images for both released
checkpoints on one GPU:

```bash
NUM_GPUS=1 NUM_SAMPLES=500 GLOBAL_BATCH_SIZE=32 \
  bash scripts/evaluate_released_imf_xl.sh
```

This checks checkpoint loading, SD-VAE decoding, all six feature extractors,
and JSON/CSV output. A smoke-test metric is not reportable.

### Run the full 50k protocol

The verified configuration uses four processes, seed 1, and global batch 256:

```bash
export NUM_GPUS=4
export NUM_SAMPLES=50000
export GLOBAL_BATCH_SIZE=256
export SEED=1

bash scripts/evaluate_released_imf_xl.sh
```

The fixed released-checkpoint protocol is iMF-XL at NFE 1, CFG 8.0 over the
interval `[0.42, 0.62]`, 50,000 samples with uniform ImageNet class coverage,
seed 1, and bf16 generation. Reduce `GLOBAL_BATCH_SIZE` if memory is limited;
it must remain divisible by `NUM_GPUS`.

The FD-Loss sampling protocol uses rank-local CUDA random-number streams.
Changing the process count changes the generated sample set and may cause small
metric differences. To compare closely with the values below, retain four
processes, seed 1, and global batch 256. The GPU model itself is not fixed.

### Verified results

The full pipeline produces the following close reproduction of Table F.7:

| Variant | Result | Incep. | ConvNeXt | DINOv2 | MAE | SigLIP | CLIP | FID | IS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FD-Inception | Paper | 0.72 | 59.13 | 64.46 | 0.18 | 7.36 | 76.46 | 0.72 | 295.0 |
| FD-Inception | Reproduced | 0.7232 | 58.1324 | 64.2228 | 0.1792 | 7.4137 | 77.6962 | 0.7232 | 295.63 |
| FD-SIM | Paper | 0.76 | 39.35 | 33.71 | 0.04 | 2.20 | 36.63 | 0.76 | 301.3 |
| FD-SIM | Reproduced | 0.7699 | 38.6449 | 33.8834 | 0.0443 | 2.2065 | 37.8099 | 0.7699 | 305.45 |

By default, generated images are stored under
`outputs/released_imf_xl_eval/`, while metric files are written to
`results/representation_eval/`. Preserve the generated folders so metrics can
be rerun without another generation pass.

To evaluate any existing flat folder of 50,000 RGB PNG images:

```bash
export IMAGE_DIR=/path/to/generated_pngs
export RUN_NAME=my_checkpoint
export NUM_GPUS=4
bash scripts/eval_representations.sh
```

See [docs/representation_evaluation.md](docs/representation_evaluation.md) for
the complete protocol, output contract, custom-checkpoint workflow, generic
Slurm example, and result acceptance checklist.

## 8. Run rFID and Reconstruction Metrics

`eval_reconstruction.py` reads exactly `$IMAGENET_ROOT/val`. It computes PSNR,
SSIM, LPIPS, writes reconstructed PNGs/NPZ, and can then be evaluated with the
same OpenAI FID backend.

```bash
# uv: source .venv/bin/activate
# Conda: conda activate grounded-frechet
python eval_reconstruction.py \
  --dataset_dir "$IMAGENET_ROOT" \
  --tokenizer_name iMF-sdvae \
  --tokenizer_ckpt_path "$SD_VAE_PATH" \
  --reconstruction_dir "$REPO_ROOT/outputs/reconstruction" \
  --eval_name pretrained \
  --eval_num_samples 500 \
  --global_batch_size 16 \
  --workers 4
```

For an adapted decoder, add:

```bash
--eval_checkpoint /path/to/checkpoint-...pth.tar
```

Then evaluate the NPZ with `eval_fid.py --metric_name rFID`. The first rFID run
may download weights used by `pyiqa`/LPIPS. On offline nodes, warm those caches
on a login node or point the relevant cache environment variables to shared
storage before submitting the job.

Use all 50,000 validation images for a reportable rFID. A smaller value only
checks the code path.

For an official multi-GPU run, use `scripts/eval_rfid_multigpu.sh`. Export the
same SD-VAE/FID variables plus `IMAGENET_ROOT`:

```bash
export GEN_PYTHON="$REPO_ROOT/.venv/bin/python"
export FID_PYTHON="$REPO_ROOT/.venv-fid/bin/python"
export NUM_GPUS=4
export NUM_SAMPLES=50000
export GLOBAL_BATCH_SIZE=64
export EVAL_NAME=pretrained50k

bash scripts/eval_rfid_multigpu.sh
```

To evaluate a post-trained decoder, additionally set:

```bash
export EVAL_CHECKPOINT=/path/to/checkpoint-...pth.tar
export EVAL_NAME=decoder_epoch10
bash scripts/eval_rfid_multigpu.sh
```

Run a smaller reconstruction smoke before the official job:

```bash
NUM_GPUS=2 NUM_SAMPLES=500 GLOBAL_BATCH_SIZE=16 EVAL_NAME=rec_smoke500 \
  bash scripts/eval_rfid_multigpu.sh
```

The same Conda `GEN_PYTHON`/`FID_PYTHON` commands shown in the gFID section
also apply to rFID.

### Calling the scripts from Slurm

The two scripts are scheduler-independent. Request the GPUs in an sbatch file,
then call one script inside the allocation; do not launch one script per GPU:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4

export NUM_GPUS=4
export GEN_PYTHON=/path/to/pytorch-env/bin/python
export FID_PYTHON=/path/to/tensorflow-env/bin/python
bash scripts/eval_gfid_multigpu.sh
```

These wrappers currently support multi-GPU evaluation on one node. Multi-node
jobs require explicit rendezvous settings and should launch the Python entries
directly with the site's recommended `torchrun`/`srun` configuration.

## 9. JAX-to-PyTorch Conversion (Advanced)

Most users should download the tested `.pt` file above. Convert manually only
when validating a new original JAX/Flax checkpoint.

Original iMF JAX archives are available from
<https://huggingface.co/Lyy0725/iMF> as `iMF-B-2.zip`, `iMF-M-2.zip`, etc.
Conversion additionally requires JAX and Flax:

```bash
# uv:
source .venv/bin/activate
uv pip install jax flax

# Conda alternative:
# conda activate grounded-frechet
# python -m pip install jax flax

python tools/convert_jax_to_pytorch.py \
  --jax_checkpoint /path/to/iMF-B-2/checkpoint_0 \
  --model_type iMF-B-2 \
  --output_path "$ASSET_ROOT/imf/converted/iMF-B-2.pt" \
  --verify
```

Checkpoint formats are intentionally separate:

- `.pt`: converted schema for `ConvertedImfWrapper`.
- `.pth`: bare official PyTorch state dict for `OfficialImfWrapper`.

Changing only the filename extension does not convert a checkpoint.

## 10. Post-Training Notes

The training entrypoint is `main.py` and currently expects `torchrun`, because
it initializes distributed training even for one GPU. Unlike the gFID path,
the current training entrypoint has not yet passed the same clean-machine smoke
test. In particular, it assumes `loss_fn.module` exists after conditional DDP
wrapping, so a reconstruction-only launch can fail before training. Do not send
a junior user directly from setup into a long `main.py` job.

Before publishing a training command, the project owner should provide a
reviewed experiment configuration and run it for one batch/one epoch with
`torchrun --standalone --nproc_per_node=1`. Confirm that it reaches an optimizer
step, saves a checkpoint containing `model`, and that the checkpoint loads in
`eval_reconstruction.py`.

Training dependencies and assets vary with the selected losses:

- `fd_weight > 0`: install `timm` and provide the matching files under
  `data/fid_stats/`; the compatible Inception implementation is included in
  `models/FDloss/inception.py`.
- `perceptual_weight > 0`: pretrained ConvNeXt/LPIPS assets may be downloaded.
- `disc_weight > 0`: provide the DINO checkpoint and set `DINO_CKPT_PATH`.

Do not assume every extractor/loss combination is ready merely because the
gFID pipeline passes. Start with a one-batch/one-epoch job and inspect the saved
checkpoint before scheduling a full run.

## 11. Troubleshooting

### `iMF checkpoint not found`

Always pass `--generator_ckpt_path`. The registry fallback expects a local
`checkpoints/iMF-B-2.pth`, which may not be the format you downloaded.

### Missing or unexpected checkpoint keys

Confirm that `--generator_name` matches the checkpoint model type. A converted
`.pt` must contain `model_type/state_dict/config`; a bare official `.pth` has a
different key namespace. Never load one backend's weights into the other.

### `Failed to load VAE` or an attempted network connection

Pass `--tokenizer_ckpt_path "$SD_VAE_PATH"` and verify that directory contains
`config.json` and model weights. The code deliberately uses local-only loading
when given a model ID rather than a local directory.

### `OpenAI Inception graph not found`

Pass `--inception_graph_path "$FID_GRAPH"` to `eval_fid.py`. The reference NPZ
and TensorFlow graph are separate downloads.

### TensorFlow is missing or breaks PyTorch dependencies

Use the uv `.venv` or Conda `grounded-frechet` environment for generation, and
the corresponding `.venv-fid` or `grounded-frechet-fid` environment for
`eval_fid.py`. The NPZ is the interface between the two environments.

### CUDA out of memory

Reduce `--global_batch_size`. On a single process this is the per-GPU batch
size; under `torchrun` it is divided by world size. iMF-XL needs substantially
more memory than iMF-B.

### `ImageFolder` reports zero classes or cannot find `val`

The path must be `$IMAGENET_ROOT/val/<class_name>/<image>`. A flat validation
archive is not accepted. For rFID, pass the parent directory as
`--dataset_dir "$IMAGENET_ROOT"`, not the `val` directory itself.

### FID is unexpectedly high

Check sample count, image shape/range, CFG setting, model variant, decoder
checkpoint, and evaluator assets. The generated NPZ must contain `arr_0` as
`uint8` NHWC images. FID from 500 images is noisy and should not be compared to
published 50k numbers.

For the multi-representation evaluator, also verify that
`data/fid_stats/guided_diffusion_stats.npz` and the other released statistics
come from `scripts/download_representation_eval_assets.sh`. Those statistics
are different from the OpenAI gFID reference NPZ.

### Multi-GPU job hangs

Launch with `torchrun`, ensure `global_batch_size` is divisible by world size,
and confirm all ranks can read checkpoints and write the output filesystem.
Plain `python eval_generation.py` intentionally runs as a single process even
inside a Slurm allocation.

## 12. Reproducibility Checklist

Before reporting a number, record:

- Git commit and whether the worktree had local changes.
- iMF model variant and checkpoint path/hash.
- Decoder checkpoint path/hash, or `pretrained`.
- CFG/no-CFG and the iMF sampling-step count.
- Number of samples and class-label schedule.
- Evaluator protocol and its reference-statistics paths/hashes.
- PyTorch, CUDA, Diffusers, TensorFlow, NumPy, and SciPy versions.
- Slurm job ID, GPU type, world size, and global batch size.

Keep the sample NPZ and result JSON together. This makes it possible to rerun
FID without regenerating images and to distinguish model changes from evaluator
changes.
