from torch import nn


class Generator(nn.Module):
    def __init__(self, generator_name, generator_ckpt_path="", resolution=256):
        super(Generator, self).__init__()
        if generator_name.startswith("iMF"):
            from models.iMF.generator import iMFGenerator

            self.model = IMFGenerator(generator_name, generator_ckpt_path, resolution)
        else:
            raise ValueError(f"Unsupported generator_name: {generator_name}")

    def eval_mode(self):
        return self.model.eval_mode()

    def standard_generation(self, batch_size, labels=None, use_cfg=False, device=None):
        return self.model.standard_generation(
            batch_size=batch_size,
            labels=labels,
            use_cfg=use_cfg,
            device=device,
        )

    def latent_to_image(self, batch_size, labels=None, use_cfg=False, device=None):
        pass

