"""RAE (Representation Autoencoder): a frozen DINOv2-B-with-registers encoder and a ViT-XL decoder
trained to invert it. The latent is continuous, 768 channels on a 16x16 grid, so there is no
codebook and no bit rate."""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CKPT = os.path.join("checkpoints", "rae", "decoders")

EVAL_SIZE = 256

# DINOv2 image-processor statistics
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)

# configs/decoder/ViTXL/config.json with patch_size / image_size set as upstream RAE does
DECODER_CONFIGS = {
    "ViTXL": {
        "hidden_size": 768,
        "patch_size": 16,
        "image_size": 256,
        "num_channels": 3,
        "decoder_hidden_size": 1152,
        "decoder_intermediate_size": 4096,
        "decoder_num_attention_heads": 16,
        "decoder_num_hidden_layers": 28,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "qkv_bias": True,
        "attention_probs_dropout_prob": 0.0,
        "hidden_dropout_prob": 0.0,
        "initializer_range": 0.02,
    },
}

MODELS = {
    "tokenizer": {
        # configs/stage1/pretrained/DINOv2-B.yaml
        "rae-dinov2b": {
            "ckpt": os.path.join(_CKPT, "dinov2", "wReg_base", "ViTXL_n08", "model.pt"),
            "encoder": "facebook/dinov2-with-registers-base",
            "encoder_input_size": 224,
            "decoder": "ViTXL",
        },
    },
}


def _entry(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown rae {kind}: {name}. "
                         f"Known: {', '.join(MODELS.get(kind, {}))}")
    return MODELS[kind][name]


def model_params(kind, name):
    entry = _entry(kind, name)
    return {"encoder": entry["encoder"], "encoder_input_size": entry["encoder_input_size"],
            "decoder_config": dict(DECODER_CONFIGS[entry["decoder"]])}


def ckpt_path(kind, name):
    rel = _entry(kind, name)["ckpt"]
    return os.path.join(_ROOT, rel) if rel else ""


def eval_size():
    return EVAL_SIZE
