from typing import Optional

import torch
from torch import nn


class ConvertedImfWrapper(nn.Module):
    """Runtime wrapper for iMF checkpoints produced by the JAX converter."""

    def __init__(self, model_type: str, checkpoint_path: str):
        super().__init__()
        from models.iMF import registry
        from tools.convert_jax_to_pytorch import MODEL_CONFIGS, MiT_PyTorch

        self.model_type = model_type
        self.checkpoint_path = checkpoint_path
        self.latent_size = registry.LATENT_SIZE
        self.num_classes = 1000

        params = registry.model_params("generator", model_type)
        self.omega = params["cfg_omega"]
        self.t_min = params["t_min"]
        self.t_max = params["t_max"]

        config = MODEL_CONFIGS[model_type]
        self.model = MiT_PyTorch(
            input_size=self.latent_size,
            patch_size=2,
            in_channels=registry.LATENT_CHANNELS,
            hidden_size=config["hidden_size"],
            num_shared_blocks=config["num_shared_blocks"],
            num_head_blocks=config["num_head_blocks"],
            num_heads=config["num_heads"],
            mlp_ratio=config["mlp_ratio"],
            num_classes=self.num_classes,
        )
        self._load_checkpoint()

    def _load_checkpoint(self):
        print(f"[ConvertedImfWrapper] Loading from {self.checkpoint_path}...")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        if not isinstance(checkpoint, dict):
            raise TypeError("Converted iMF checkpoint must be a dictionary")

        checkpoint_type = checkpoint.get("model_type")
        if checkpoint_type and checkpoint_type != self.model_type:
            raise ValueError(
                f"Checkpoint contains {checkpoint_type}, but {self.model_type} was requested"
            )

        state_dict = checkpoint.get("state_dict", checkpoint)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "Converted iMF checkpoint does not match the model: "
                f"missing={missing[:8]} unexpected={unexpected[:8]}"
            )
        print(f"[ConvertedImfWrapper] Loaded {self.model_type}")

    @torch.no_grad()
    def generate(
        self,
        batch_size: int,
        labels: Optional[torch.Tensor] = None,
        num_steps: int = 1,
        use_cfg: bool = True,
        device: str = "cuda",
        generator: Optional[torch.Generator] = None,
        seeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from models.iMF.generator_arch import BatchGenerator

        if seeds is not None:
            rng = BatchGenerator(device, seeds)
            noise = rng.randn(
                (batch_size, self.latent_size, self.latent_size, 4),
                dtype=next(self.model.parameters()).dtype,
            )
            if labels is None:
                labels = rng.randint(0, self.num_classes, (batch_size,))
        else:
            noise = torch.randn(
                batch_size,
                self.latent_size,
                self.latent_size,
                4,
                device=device,
                generator=generator,
                dtype=next(self.model.parameters()).dtype,
            )
            if labels is None:
                labels = torch.randint(0, self.num_classes, (batch_size,), device=device)

        labels = labels.to(device)
        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        omega = self.omega if use_cfg else 1.0
        t_min = self.t_min if use_cfg else 0.0
        t_max = self.t_max if use_cfg else 1.0
        for step in range(num_steps):
            noise = self.model.sample_one_step(
                noise, labels, step, t_steps, omega, t_min, t_max
            )
        return noise.permute(0, 3, 1, 2)
