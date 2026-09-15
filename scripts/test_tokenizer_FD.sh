#!/usr/bin/env bash
#SBATCH --job-name=test_tokenizer_FD
#SBATCH --account=aip-radu23
#SBATCH --array=0-35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:29:59
#SBATCH --gres=gpu:1
#SBATCH --output=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/test_tokenizer_FD_%A_%a.out
#SBATCH --error=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/logs/test_tokenizer_FD_%A_%a.err

set -euo pipefail

ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss"
SCRATCH_ROOT="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
export IMAGENET_ROOT="${IMAGENET_ROOT:-/datasets/imagenet}"
export TOKENIZER_NAME="${TOKENIZER_NAME:-vavae}"
export TOKENIZER_CKPT="${TOKENIZER_CKPT:-/home/jiyichen/scratch/fdrec/checkpoints/klvae/vavae}"
# This directory contains fid_stats/train_*.npz, not reconstruction statistics.
export FID_STATS_DIR="${FID_STATS_DIR:-$SCRATCH_ROOT/reference_stats/training}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SCRATCH_ROOT/checkpoint/B1.1-VAVAE-16-Single}"
export CHECKPOINT_GLOB="${CHECKPOINT_GLOB:-*.pth.tar}"
export EVAL_CHECKPOINT="${EVAL_CHECKPOINT:-}"
export RESULT_DIR="${RESULT_DIR:-$SCRATCH_ROOT/results/B1.1-VAVAE-16-Single-training-reference}"
export NUM_SAMPLES="${NUM_SAMPLES:-50000}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export WORKERS="${WORKERS:-4}"
export RESOLUTION="${RESOLUTION:-256}"
export SEED="${SEED:-3407}"
export HF_HOME="${HF_HOME:-/home/jiyichen/scratch/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-/home/jiyichen/scratch/torch_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/jiyichen/scratch/cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "$ROOT"
"$PYTHON" -u - <<'PY'
import csv
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset

from data.dataloader import build_dataloader
from eval_epoch import eval_reconstruction_performance
from models.FDloss.registry import EXTRACTOR_REGISTRY
from models.tokenizer import Tokenizer

if not torch.cuda.is_available():
    raise RuntimeError("This evaluation requires one CUDA GPU.")

# Override only the in-memory reconstruction reference paths. Use the exact
# training filenames in the registry, with no renaming or copying of NPZ files.
stats_dir = Path(os.environ["FID_STATS_DIR"]).resolve()
for cfg in EXTRACTOR_REGISTRY.values():
    stats_path = stats_dir / "fid_stats" / Path(cfg.train_stats_path).name
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)
    cfg.rec_stats_path = str(stats_path)

if os.environ["EVAL_CHECKPOINT"]:
    checkpoints = [Path(os.environ["EVAL_CHECKPOINT"])]
else:
    checkpoints = sorted(Path(os.environ["CHECKPOINT_DIR"]).glob(os.environ["CHECKPOINT_GLOB"]))
    if not checkpoints:
        raise FileNotFoundError("No matching evaluation checkpoints")
    # sbatch: one checkpoint per array task. Direct bash: all matching checkpoints.
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        task = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if not 0 <= task < len(checkpoints):
            raise ValueError(f"Array index {task} outside {len(checkpoints)} checkpoints")
        checkpoints = [checkpoints[task]]

args = SimpleNamespace(
    dataset_dir=os.environ["IMAGENET_ROOT"],
    dataset_name="ImageNet",
    resolution=int(os.environ["RESOLUTION"]),
    workers=int(os.environ["WORKERS"]),
    batch_size=int(os.environ["GLOBAL_BATCH_SIZE"]),
    use_jax=False,
)
if args.batch_size < 1 or args.workers < 0:
    raise ValueError("Batch size must be positive and workers nonnegative")
loader, _, dataset_size = build_dataloader(args, split="val")
num_samples = min(int(os.environ["NUM_SAMPLES"]), dataset_size)
if num_samples < 10:
    raise ValueError("At least 10 images are required for the 10-split Inception Score")
if num_samples < dataset_size:
    loader = DataLoader(
        Subset(loader.dataset, range(num_samples)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=args.workers > 0,
    )

output_dir = Path(os.environ["RESULT_DIR"])
output_dir.mkdir(parents=True, exist_ok=True)
tokenizer = Tokenizer(
    tokenizer_name=os.environ["TOKENIZER_NAME"],
    tokenizer_ckpt_path=os.environ["TOKENIZER_CKPT"],
    training_mode="encoder_decoder",
).cuda()
print(f"Evaluating {num_samples} validation images against training references: {stats_dir}")

for checkpoint_path in checkpoints:
    seed = int(os.environ["SEED"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
    tokenizer.load_state_dict(state, strict=True)
    epoch = checkpoint.get("epoch", 0)
    del checkpoint, state
    print(f"Loaded fine-tuned checkpoint: {checkpoint_path}", flush=True)

    results = eval_reconstruction_performance(
        model=tokenizer,
        epoch=epoch,
        val_dataloader=loader,
        len_val_set=num_samples,
        fid_stats_dir=str(stats_dir),
    )
    result_csv = output_dir / (
        checkpoint_path.name.removesuffix(".pth.tar") + "_training-reference.csv"
    )
    result = {key: float(value) for key, value in results.items()}
    result.update(
        tokenizer_name=os.environ["TOKENIZER_NAME"],
        tokenizer_checkpoint=os.path.abspath(os.environ["TOKENIZER_CKPT"]),
        evaluation_checkpoint=str(checkpoint_path.resolve()),
        epoch=epoch,
        fid_stats_dir=str(stats_dir),
        reference_split="training",
        evaluation_split="val",
        seed=seed,
        num_samples=num_samples,
    )
    with result_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)
    for key, value in result.items():
        print(f"  {key}: {value}")
    print(f"Saved metrics to {result_csv}", flush=True)
PY
