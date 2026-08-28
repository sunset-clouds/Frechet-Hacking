"""MAETok-B-128: 128 continuous 1D tokens of dim 32, ViT-B encoder, MoVQ ViT-B decoder."""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CKPT = os.path.join("checkpoints", "maetok")

EVAL_SIZE = 256

# config.json of MAETok/maetok-b-128, fields the encode/decode path reads
ARCH_DEFAULTS = {
    "image_size": 256,
    "base_image_size": 256,
    "codebook_embed_dim": 32,
    "num_latent_tokens": 128,
    "enc_type": "vit",
    "dec_type": "vit",
    "encoder_model": "vit_base_patch14_dinov2.lvd142m",
    "decoder_model": "vit_base_patch14_dinov2_movqv2",
    "to_pixel": "linear",
    "enc_tuning_method": "full",
    "dec_tuning_method": "full",
    "enc_pretrained": False,
    "dec_pretrained": False,
    "enc_patch_size": 16,
    "dec_patch_size": 16,
    "enc_drop_path_rate": 0.0,
    "dec_drop_path_rate": 0.0,
    "dec_cls_token": False,
    "use_ape": False,
    "use_rope": True,
    "rope_mixed": True,
    "rope_theta": 10.0,
    "enc_token_drop": 0.0,
    "enc_token_drop_max": 0.6,
}

MODELS = {
    "tokenizer": {
        "maetok-b128": {"ckpt": os.path.join(_CKPT, "maetok-b-128", "model.safetensors")},
    },
}

_NON_ARCH = ("ckpt",)


def _entry(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown maetok {kind}: {name}. "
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


def eval_size():
    return EVAL_SIZE


def token_length(name):
    return model_params("tokenizer", name)["num_latent_tokens"]
