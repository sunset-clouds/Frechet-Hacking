import torch
from torch import nn
from torch.nn import functional as F

from models.generator import Generator
from models.tokenizer import Tokenizer


class GroundedFrechetModel(nn.Module):
    def __init__(self, args):
        super(GroundedFrechetModel, self).__init__()
        self.args = args
        self.tokenizer = Tokenizer(args.tokenizer_name, args.tokenizer_ckpt_path)
        self.generator = Generator(
            args.generator_name,
            args.generator_ckpt_path,
            resolution=args.resolution,
        )
        self.use_cfg = args.use_cfg
        self.eval_mode()

    def eval_mode(self):
        self.tokenizer.eval_mode()
        self.generator.eval_mode()

    def train_mode(self):
        self.tokenizer.train_mode()
        self.generator.eval_mode()

    @property
    def last_layer(self):
        return self.tokenizer.last_layer

    def trainable_parameters(self):
        return self.tokenizer.trainable_parameters()

    def standard_reconstruction(self, x):
        return self.tokenizer.standard_reconstruction(x)

    def grounded_reconstruction(self, x, labels=None):
        latents = self.tokenizer.extract_latents(x)
        grounded_latents = self.generator.grounded_latent(
            latents,
            labels=labels,
            use_cfg=self.use_cfg,
        )
        return self.tokenizer.latent_to_image(grounded_latents)

    def standard_generation(self, labels, token_length=None):
        latents = self.generator.standard_generation(
            batch_size=labels.size(0),
            labels=labels,
            use_cfg=self.use_cfg,
            device=labels.device,
        )
        return self.tokenizer.latent_to_image(latents)

    def forward(self, x, labels=None):
        return self.grounded_reconstruction(x, labels=labels)

    def collect_eval_info(self, x, labels=None):
        x_rec = self.grounded_reconstruction(x, labels=labels)
        rec_loss = F.mse_loss(x.contiguous(), x_rec.contiguous())
        return x_rec, rec_loss
