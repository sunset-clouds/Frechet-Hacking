import os


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL_SIZE = 256
LATENT_SIZE = 32
LATENT_CHANNELS = 4
VAE_SCALE_FACTOR = 8

VAE_DEFAULTS = {
    "vae_type": "mse",
    "vae_model": "stabilityai/sd-vae-ft-mse",
    "local_files_only": True,
    "latent_mean": [0.86488, -0.27787343, 0.21616915, 0.3738409],
    "latent_std": [4.85503674, 5.31922414, 3.93725398, 3.9870003],
}

GENERATOR_DEFAULTS = {
    "maximum_noise_level": 0.8,
    "normalized": False,
    "fixed_noise": False,
    "num_steps": 1,
    "use_cfg": False,
}

MODELS = {
    "tokenizer": {
        "iMF-sdvae": {
            "ckpt": "",
            "vae_type": "mse",
        },
    },
    "generator": {
        "iMF-B-2": {
            "ckpt": os.path.join("checkpoints", "iMF-B-2.pth"),
            "model_type": "iMF-B-2",
            "cfg_omega": 8.0,
            "t_min": 0.4,
            "t_max": 0.65,
        },
        "iMF-M-2": {
            "ckpt": os.path.join("checkpoints", "iMF-M-2.pth"),
            "model_type": "iMF-M-2",
            "cfg_omega": 10.5,
            "t_min": 0.4,
            "t_max": 0.6,
        },
        "iMF-L-2": {
            "ckpt": os.path.join("checkpoints", "iMF-L-2.pth"),
            "model_type": "iMF-L-2",
            "cfg_omega": 10.5,
            "t_min": 0.4,
            "t_max": 0.6,
        },
        "iMF-XL-2": {
            "ckpt": os.path.join("checkpoints", "iMF-XL-2.pth"),
            "model_type": "iMF-XL-2",
            "cfg_omega": 8.0,
            "t_min": 0.42,
            "t_max": 0.62,
        },
    },
}


def model_params(kind, name):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown iMF {kind}: {name}")
    return {k: v for k, v in MODELS[kind][name].items() if k != "ckpt"}


def ckpt_path(kind, name, resolution=None):
    if kind not in MODELS or name not in MODELS[kind]:
        raise ValueError(f"Unknown iMF {kind}: {name}")
    rel_path = MODELS[kind][name]["ckpt"]
    return os.path.join(_ROOT, rel_path) if rel_path else ""


def eval_size():
    return EVAL_SIZE
