#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
CACHE_ROOT="${CACHE_ROOT:-$(dirname "$REPO_ROOT")}"

export HF_HOME="${HF_HOME:-$CACHE_ROOT/hf_cache}"
mkdir -p "$HF_HOME"

cd "$REPO_ROOT"
"$PYTHON" tools/download_released_imf_xl_assets.py --root "$REPO_ROOT"
