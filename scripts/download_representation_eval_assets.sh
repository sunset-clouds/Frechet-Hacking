#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
CACHE_ROOT="${CACHE_ROOT:-$(dirname "$REPO_ROOT")}"

export HF_HOME="${HF_HOME:-$CACHE_ROOT/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$CACHE_ROOT/torch_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT/.cache}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME"

cd "$REPO_ROOT"
"$PYTHON" tools/prepare_representation_eval_assets.py --root "$REPO_ROOT"
"$PYTHON" tools/cache_representation_extractors.py
