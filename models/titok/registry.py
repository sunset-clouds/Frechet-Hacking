"""TiTok L-32 / B-64. CONFIGS = upstream's titok_l32.yaml / titok_b64.yaml, field names kept."""

import os

from omegaconf import OmegaConf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CKPT = os.path.join("checkpoints", "titok")

EVAL_SIZE = 256
CODEBOOK_SIZE = 4096


def _config(size, tokens):
    return {"model": {"vq_model": {
        "codebook_size": CODEBOOK_SIZE, "token_size": 12, "use_l2_norm": True,
        "commitment_cost": 0.25, "vit_enc_model_size": size, "vit_dec_model_size": size,
        "vit_enc_patch_size": 16, "vit_dec_patch_size": 16, "num_latent_tokens": tokens,
        "finetune_decoder": True}},
        "dataset": {"preprocessing": {"crop_size": EVAL_SIZE}}}


CONFIGS = {"L32": _config("large", 32), "B64": _config("base", 64)}

MODELS = {
    "tokenizer": {
        "titok-l32": {"ckpt": os.path.join(_CKPT, "tokenizer_titok_l32.bin"), "config": "L32"},
        "titok-b64": {"ckpt": os.path.join(_CKPT, "tokenizer_titok_b64.bin"), "config": "B64"},
    },
}


def config(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown titok {kind}: {name}")
    return OmegaConf.create(CONFIGS[MODELS[kind][name]["config"]])


def ckpt_path(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown titok {kind}: {name}")
    return os.path.join(_ROOT, MODELS[kind][name]["ckpt"])


def eval_size():
    return EVAL_SIZE


def token_length(name):
    return int(config("tokenizer", name).model.vq_model.num_latent_tokens)
