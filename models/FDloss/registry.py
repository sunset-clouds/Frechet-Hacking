import os
from typing import Optional


FD_LOSS_DEFAULTS = {
    "ema_beta": 0.99,
    "queue_size": 8192,
    "fid_norm_eps": 1e-6,
    "use_sigma_ref_sqrt": True,
}


class ExtractorConfig:
    def __init__(
        self,
        model_name: str,
        feat_dim: int,
        target_size: int,
        stats_path: str,
        pool_type: str = "cls",
        is_inception: bool = False,
    ):
        self.model_name = model_name
        self.feat_dim = feat_dim
        self.target_size = target_size
        self.stats_path = stats_path
        self.pool_type = pool_type
        self.is_inception = is_inception


_STATS_ROOT = os.path.join("data", "fid_stats")


EXTRACTOR_REGISTRY = {
    "Inception-v3": ExtractorConfig(
        model_name="inception",
        feat_dim=2048,
        target_size=299,
        stats_path=os.path.join(_STATS_ROOT, "guided_diffusion_stats.npz"),
        is_inception=True,
    ),
    "ConvNeXt-v2": ExtractorConfig(
        model_name="convnextv2_base.fcmae_ft_in22k_in1k",
        feat_dim=1024,
        target_size=224,
        stats_path=os.path.join(_STATS_ROOT, "convnext_in256_t224_stats.npz"),
    ),
    "DINOv2": ExtractorConfig(
        model_name="vit_large_patch14_dinov2.lvd142m",
        feat_dim=1024,
        target_size=256,
        stats_path=os.path.join(
            _STATS_ROOT,
            "vit_large_patch14_dinov2_lvd142m_in256_t256_stats.npz",
        ),
    ),
    "MAE": ExtractorConfig(
        model_name="vit_large_patch16_224.mae",
        feat_dim=1024,
        target_size=224,
        stats_path=os.path.join(
            _STATS_ROOT,
            "vit_large_patch16_224_mae_in256_t224_stats.npz",
        ),
    ),
    "SigLIP2": ExtractorConfig(
        model_name="vit_so400m_patch16_siglip_256.v2_webli",
        feat_dim=1152,
        target_size=224,
        stats_path=os.path.join(
            _STATS_ROOT,
            "vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz",
        ),
    ),
    "CLIP": ExtractorConfig(
        model_name="vit_large_patch14_clip_224.openai",
        feat_dim=1024,
        target_size=256,
        stats_path=os.path.join(
            _STATS_ROOT,
            "vit_large_patch14_clip_224_openai_in256_t256_stats.npz",
        ),
    ),
}


def get_extractor_config(extractor_name: str) -> ExtractorConfig:
    if extractor_name not in EXTRACTOR_REGISTRY:
        names = ", ".join(EXTRACTOR_REGISTRY)
        raise ValueError(f"Unsupported extractor_name '{extractor_name}'. Available: {names}")
    return EXTRACTOR_REGISTRY[extractor_name]


def get_fd_loss_default(name: str, override: Optional[object] = None):
    if override is not None:
        return override
    if name not in FD_LOSS_DEFAULTS:
        raise KeyError(f"Unknown FD loss default '{name}'")
    return FD_LOSS_DEFAULTS[name]
