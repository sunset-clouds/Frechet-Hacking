#!/usr/bin/env bash
# Training preflight for a Grounded-Frechet-Loss checkout on a Compute Canada login node.
#
#   cd <Grounded-Frechet-Loss> && source .venv/bin/activate && bash tools/preflight_grounded.sh
#
# Checks the packages, points the model caches at /scratch, downloads every pretrained asset the
# training reads (FD extractors, Inception, LPIPS, DINO discriminator, DINOv2 for RAE), builds every
# tokenizer with its released weights, then re-imports the cache-dependent one offline the way a
# compute node will. STATS names the reference-statistics root to check.
set -euo pipefail
: "${HF_HOME:=/scratch/$USER/hf_cache}"
: "${TORCH_HOME:=/scratch/$USER/torch_cache}"
: "${STATS:=/home/$USER/projects/aip-radu23/$USER/my_scratch/reference_stats}"
export HF_HOME TORCH_HOME
echo "HF_HOME=$HF_HOME  TORCH_HOME=$TORCH_HOME"

echo "== packages"
python - <<'PY'
import importlib
for m in ("torch", "timm", "diffusers", "transformers", "safetensors", "omegaconf"):
    v = importlib.import_module(m); print(f"  {m:12s} {getattr(v, '__version__', '')}")
PY

echo "== FD extractors, Inception, LPIPS, DINO discriminator"
python - <<'PY'
import os, torch
from models.FDloss.registry import EXTRACTOR_REGISTRY
from models.FDloss.feature_extractor import load_repr_model
stats = os.environ["STATS"]
for name, cfg in EXTRACTOR_REGISTRY.items():
    load_repr_model(cfg.model_name, device="cpu", target_size=cfg.target_size)
    missing = [p for p in (cfg.gen_stats_path, cfg.rec_stats_path, cfg.train_stats_path)
               if not os.path.exists(os.path.join(stats, p))]
    print(f"  cached {name:12s}" + (f"  MISSING stats: {missing}" if missing else ""))
try:
    from models.lpips import LPIPS; LPIPS(); print("  cached LPIPS")
except Exception as e:
    print(f"  LPIPS not ready: {e}")
torch.hub.load_state_dict_from_url(
    "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth",
    map_location="cpu", progress=False)
print("  cached DINO discriminator")
PY

echo "== tokenizers (released weights, CPU)"
python - <<'PY'
from models.adapter import tokenizer_names, build
for name in tokenizer_names():
    tok = build(name)
    print(f"  built {name:14s} {sum(p.numel() for p in tok.trainable_parameters()) / 1e6:7.1f}M trainable")
PY

echo "== offline re-import (what a compute node sees)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -c "
from models.adapter import build; build('rae-dinov2b'); print('  rae-dinov2b loads offline')"
echo "preflight done"
