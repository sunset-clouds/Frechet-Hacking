"""KL autoencoders in diffusers' AutoencoderKL format: SD-VAE, VA-VAE, REPA-E SD-VAE."""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CKPT = os.path.join("checkpoints", "klvae")

EVAL_SIZE = 256

MODELS = {
    "tokenizer": {
        # stabilityai/sd-vae-ft-mse, f8, 4 channels
        "sdvae": {"ckpt": os.path.join(_CKPT, "sdvae")},
        # hustvl VA-VAE f16d32, REPA-E/vavae-hf packaging
        "vavae": {"ckpt": os.path.join(_CKPT, "vavae")},
        # REPA-E/e2e-sdvae-hf: SD-VAE after end-to-end tuning
        "repae-sdvae": {"ckpt": os.path.join(_CKPT, "repae-sdvae")},
    },
}


def ckpt_path(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown klvae {kind}: {name}")
    return os.path.join(_ROOT, MODELS[kind][name]["ckpt"])


def eval_size():
    return EVAL_SIZE
