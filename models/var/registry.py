"""VAR's multi-scale VQVAE (vae_ch160v4096z32): ten scale maps, 1+4+...+256 = 680 indices over
a 4096 codebook."""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL_SIZE = 256
CODEBOOK_SIZE = 4096
PATCH_NUMS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
NUM_LATENT_TOKENS = sum(p * p for p in PATCH_NUMS)   # 680

VQVAE_ARGS = {"vocab_size": CODEBOOK_SIZE, "z_channels": 32, "ch": 160, "share_quant_resi": 4,
              "v_patch_nums": PATCH_NUMS, "test_mode": True}

MODELS = {
    "tokenizer": {
        "var-vqvae": {"ckpt": os.path.join("checkpoints", "var", "vae_ch160v4096z32.pth")},
    },
}


def ckpt_path(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown var {kind}: {name}")
    return os.path.join(_ROOT, MODELS[kind][name]["ckpt"])


def eval_size():
    return EVAL_SIZE


def token_length(resolution=EVAL_SIZE):
    _ = resolution
    return NUM_LATENT_TOKENS
