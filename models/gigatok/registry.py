"""GigaTok VQ_SS256. TOK_INIT_ARGS = model.init_args of upstream's VQ_SS256.yaml plus
out_inner_dim=768 (the distillation width upstream derives from trainer.distill_loss)."""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL_SIZE = 256
CODEBOOK_SIZE = 16384
CODEBOOK_EMBED_DIM = 8
NUM_LATENT_TOKENS = 256          # 1D tokens

# the quantiser sees the 1D sequence as a (B, embed_dim, 1, T) image
LATENT_SHAPE = (1, NUM_LATENT_TOKENS)

TOK_INIT_ARGS = {
    "codebook_size": CODEBOOK_SIZE, "codebook_embed_dim": CODEBOOK_EMBED_DIM,
    "codebook_l2_norm": True, "codebook_show_usage": True, "commit_loss_beta": 0.25,
    "entropy_loss_ratio": 0.0,
    "encoder_ch_mult": [1, 1, 2, 2, 4], "decoder_ch_mult": [1, 1, 2, 2, 4],
    "model_size": None, "encoder_size": "small", "decoder_size": "small",
    "num_latent_tokens": NUM_LATENT_TOKENS, "z_channels": 256, "dropout_p": 0.0,
    "multi_level_query_init": True,
    "last_level_2d_query_init": False, "multi_level_2d_query_init": False,
    "adaptive_gn": True, "d2s_up": True, "rot": True, "use_attn": False,
    "fea_rec_loss_type": "mse", "fea_rec_loss_weight": 1.0, "distill_depth": 3,
    "out_inner_dim": 768,
}

MODELS = {
    "tokenizer": {
        "gigatok-vqss": {"ckpt": os.path.join("checkpoints", "gigatok", "VQ_SS256_e100.pt")},
    },
}


def ckpt_path(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown gigatok {kind}: {name}")
    return os.path.join(_ROOT, MODELS[kind][name]["ckpt"])


def eval_size():
    return EVAL_SIZE


def token_length(resolution=EVAL_SIZE):
    _ = resolution
    return NUM_LATENT_TOKENS
