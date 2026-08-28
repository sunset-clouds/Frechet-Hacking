import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CKPT = os.path.join("checkpoints", "llamagen", "tokenizer")

EVAL_SIZE = 256

# shared by VQ-16 and VQ-8
ARCH_DEFAULTS = {
    "codebook_size": 16384,
    "codebook_embed_dim": 8,
    "codebook_l2_norm": True,
    "z_channels": 256,
    "dropout_p": 0.0,
}

MODELS = {
    "tokenizer": {
        "llamagen-vq16": {
            "ckpt": os.path.join(_CKPT, "vq_ds16_c2i.pt"),
            "scale_factor": 16,
            "encoder_ch_mult": [1, 1, 2, 2, 4],
            "decoder_ch_mult": [1, 1, 2, 2, 4],
        },
        "llamagen-vq8": {
            "ckpt": os.path.join(_CKPT, "vq_ds8_c2i.pt"),
            "scale_factor": 8,
            "encoder_ch_mult": [1, 2, 2, 4],
            "decoder_ch_mult": [1, 2, 2, 4],
        },
    },
}

_NON_ARCH = ("ckpt", "scale_factor")


def _entry(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown llamagen {kind}: {name}. "
                         f"Known: {', '.join(MODELS.get(kind, {}))}")
    return MODELS[kind][name]


def model_params(kind, name):
    entry = _entry(kind, name)
    params = dict(ARCH_DEFAULTS)
    params.update({k: v for k, v in entry.items() if k not in _NON_ARCH})
    return params


def ckpt_path(kind, name):
    rel = _entry(kind, name)["ckpt"]
    return os.path.join(_ROOT, rel) if rel else ""


def scale_factor(name):
    return _entry("tokenizer", name)["scale_factor"]


def eval_size():
    return EVAL_SIZE


def token_length(name, resolution=EVAL_SIZE):
    grid = resolution // scale_factor(name)
    return grid * grid


def latent_resolution(name, resolution=EVAL_SIZE):
    grid = resolution // scale_factor(name)
    return (grid, grid)
