import os
import torch
from torch import nn
from models.iMF import registry

class iMFGenerator(nn.Module):
    def __init__(self, generator_name, ckpt_path="", resolution=256):
        super(iMFGenerator, self).__init__()
        self.generator_name = generator_name
        self.params = registry.model_params("generator", generator_name)
        self.ckpt_path = ckpt_path or registry.ckpt_path("generator", generator_name)
        self.resolution = resolution
        self.latent_size = resolution // registry.VAE_SCALE_FACTOR
        self.model = self._build_model()
        self.eval_mode()

    def _build_model(self):
        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(
                f"iMF checkpoint not found: {self.ckpt_path}. "
                "Pass --generator_ckpt_path or update models/iMF/registry.py."
            )

        suffix = os.path.splitext(self.ckpt_path)[1].lower()
        if suffix == ".pth":
            from models.iMF.generator_arch import OfficialImfWrapper
            return OfficialImfWrapper(self.params["model_type"], self.ckpt_path)

        if suffix == ".pt":
            from models.iMF.converted_generator import ConvertedImfWrapper
            return ConvertedImfWrapper(self.params["model_type"], self.ckpt_path)

        raise ValueError(
            "Unsupported iMF checkpoint format. Use an official .pth checkpoint or a .pt "
            "checkpoint produced by tools/convert_jax_to_pytorch.py."
        )

    def eval_mode(self):
        self.eval()
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def standard_generation(self, batch_size, labels=None, use_cfg=False, device=None, seeds=None):
        if device is None:
            device = next(self.model.parameters()).device

        if labels is not None:
            labels = labels.to(device)

        with torch.no_grad():
            return self.model.generate(
                batch_size=batch_size,
                labels=labels,
                num_steps=registry.GENERATOR_DEFAULTS["num_steps"],
                use_cfg=use_cfg,
                device=device,
                seeds=seeds,
            )
