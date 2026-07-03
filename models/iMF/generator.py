import os

import torch
from torch import nn

from models.iMF import registry


class IMFGenerator(nn.Module):
    def __init__(self, generator_name, ckpt_path="", resolution=256):
        super(IMFGenerator, self).__init__()
        self.generator_name = generator_name
        self.params = registry.model_params("generator", generator_name)
        self.ckpt_path = ckpt_path
        self.resolution = resolution
        self.latent_size = resolution // registry.VAE_SCALE_FACTOR
        self.model = self._build_model()
        self.eval_mode()

    def _build_model(self):
        if not self.ckpt_path:
            raise ValueError(
                f"No checkpoint path configured for {self.generator_name}. "
                "Pass --generator_ckpt_path or update models/iMF/registry.py."
            )
        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(
                f"iMF checkpoint not found: {self.ckpt_path}. "
                "Pass --generator_ckpt_path or update models/iMF/registry.py."
            )

        if self.ckpt_path.endswith(".pth"):
            try:
                from models.iMF.imf_official import OfficialImfWrapper
            except ImportError:
                try:
                    from models.imf_official import OfficialImfWrapper
                except ImportError as exc:
                    raise ImportError(
                        "Official iMF checkpoints require an OfficialImfWrapper backend."
                    ) from exc
            return OfficialImfWrapper(self.params["model_type"], self.ckpt_path)

        raise ValueError(
            "Only official iMeanFlow .pth checkpoints are supported by the built-in iMF backend. "
            "Add a converted-checkpoint backend in models/iMF before using this checkpoint."
        )

    def eval_mode(self):
        self.eval()
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def grounded_latent(self, latents, labels=None, use_cfg=False):
        kwargs = {
            "maximum_noise_level": registry.GENERATOR_DEFAULTS["maximum_noise_level"],
            "normalized": registry.GENERATOR_DEFAULTS["normalized"],
            "labels": labels,
            "num_steps": registry.GENERATOR_DEFAULTS["num_steps"],
            "use_cfg": use_cfg,
            "fixed_noise": registry.GENERATOR_DEFAULTS["fixed_noise"],
        }
        if hasattr(self.model, "denoise_from_encoder_latent"):
            with torch.no_grad():
                return self.model.denoise_from_encoder_latent(latents, **kwargs)

        noise_level = registry.GENERATOR_DEFAULTS["maximum_noise_level"]
        z_noisy, _ = self.model.add_noise(latents, noise_level)
        with torch.no_grad():
            return self.model.denoise(
                z_noisy,
                noise_level,
                labels=labels,
                num_steps=registry.GENERATOR_DEFAULTS["num_steps"],
                use_cfg=use_cfg,
            )

    def standard_generation(self, batch_size, labels=None, use_cfg=False, device=None):
        if device is None:
            device = labels.device if labels is not None else _module_device(self.model)
        with torch.no_grad():
            return self.model.generate(
                batch_size=batch_size,
                labels=labels,
                num_steps=registry.GENERATOR_DEFAULTS["num_steps"],
                use_cfg=use_cfg,
                device=device,
            )


def _module_device(module):
    for param in module.parameters():
        return param.device
    for buffer in module.buffers():
        return buffer.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
